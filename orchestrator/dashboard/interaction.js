// Continuous local wake-word/command recognition and execution-driven presentation.
(() => {
const $=id=>document.getElementById(id), sleep=ms=>new Promise(r=>setTimeout(r,ms));
let enabled=false, owner=false, busy=false, cams=['overview-cam','cam'], ended=false;
let context, stream, processor, source, chunks=[], size=0, lastVoice=0, activated=0;
let capturing=false, reviewing=false, revision=0, inference=false, sending=false, lastText='', speechReady={};
let audio=null, speechQueue=[], speaking=false, audioGeneration=0, lastPresentation=null;
let spokenText='';
let viewGeneration=0, seen=new Set(), releaseOwnership=null;
const status=t=>{$('voiceStatus').textContent=t;$('interactionStatus').textContent=t;};
const wake=/\bhey[\s,]+robot\b[\s,.!:]*/i;
const isStop=t=>/^(?:please\s+)?(?:stop|abort|cancel)(?:\s+(?:the\s+)?(?:mission|task|robot))?[.!]?$/i.test(t.trim());
function clearAudio(){chunks=[];size=0;}
function listen(show=true){capturing=true;reviewing=false;activated=performance.now();revision++;lastText='';$('liveTranscript').textContent='';$('speechDone').disabled=true;$('speechReviewStatus').textContent='Speak, then click Done to run the displayed command. Redo starts over.';$('listeningOverlay').hidden=!show;}
function finishListening(){capturing=false;reviewing=false;revision++;clearAudio();$('listeningOverlay').hidden=true;}
$('speechDone').onclick=async()=>{if(!capturing||!lastText.trim()||sending)return;const reviewed=lastText;$('speechDone').disabled=true;await submit(reviewed);};
$('speechRedo').onclick=()=>{if(!enabled||sending)return;clearAudio();listen();status('Recording again. Click Done when satisfied.');};
function wav(parts){const n=parts.reduce((s,p)=>s+p.length,0),v=new DataView(new ArrayBuffer(44+n*2));
 const str=(o,s)=>{for(let i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i));};
 str(0,'RIFF');v.setUint32(4,36+n*2,true);str(8,'WAVE');str(12,'fmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);
 v.setUint32(24,16000,true);v.setUint32(28,32000,true);v.setUint16(32,2,true);v.setUint16(34,16,true);str(36,'data');v.setUint32(40,n*2,true);
 let o=44;for(const p of parts)for(const x of p){v.setInt16(o,Math.max(-1,Math.min(1,x))*32767,true);o+=2;}return v.buffer;}
window.stopVoice=()=>{audioGeneration++;speechQueue=[];if(audio){audio.pause();audio.dispatchEvent(new Event('ended'));}};
window.cancelVoiceInput=()=>{finishListening();};
async function say(text){
 if(!owner||!$('speakProgress').checked||speechReady.tts!=='ready')return;
 speechQueue.push(text);if(speaking)return;speaking=true;
 try{while(speechQueue.length){const text=speechQueue.shift(),g=audioGeneration;
  const r=await fetch('/api/speech/synthesize',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:text.slice(0,400)})});
  if(!r.ok)throw Error((await r.json()).error);const blob=await r.blob();if(g!==audioGeneration)continue;
  const url=URL.createObjectURL(blob);audio=new Audio(url);spokenText=text;
  try{await new Promise((resolve,reject)=>{audio.onended=resolve;audio.onerror=()=>reject(Error('Playback failed'));audio.play().catch(reject);});}
  finally{URL.revokeObjectURL(url);audio=null;}
 }}catch(e){status('Speech: '+e.message);}finally{speaking=false;}
}
$('speakProgress').onchange=()=>{if(!$('speakProgress').checked)window.stopVoice();};
async function submit(text){
 if(isStop(text)){finishListening();window.stopVoice();await fetch('/api/abort',{method:'POST'});status('Abort sent.');return;}
 if(sending){finishListening();status('Another command is being interpreted.');return;}
 if(busy){finishListening();status('A mission is running. Say Hey robot, abort to stop it.');say('A mission is already running.');return;}
 sending=true;finishListening();$('voiceTranscript').textContent='Last voice input: '+text;
 try{const r=await fetch('/api/order',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,request_id:crypto.randomUUID()})});
  const j=await r.json();if(!j.ok){status(j.error);say('Process failed.');}else status('Mission started. Listening for Hey robot.');
 }catch(e){status('Command could not be submitted: '+e.message);say('Process failed.');}finally{sending=false;}
}
async function recognize(){
 if(!enabled||inference||reviewing||speechReady.stt!=='ready'||!size)return;
 const now=performance.now();if(!capturing&&now-lastVoice>2200)return;
 if(capturing&&now-activated>25000){reviewing=true;$('speechReviewStatus').textContent='Recording paused. Review the text, then click Done or Redo.';return;}
 inference=true;const g=revision,parts=chunks.slice(),voiceAt=lastVoice;
 const final=capturing&&now-lastVoice>1000&&!!lastText;
 try{const r=await fetch('/api/speech/transcribe',{method:'POST',headers:{'Content-Type':'audio/wav'},body:wav(parts)});
  const j=await r.json();if(!r.ok)throw Error(j.error);if(g!==revision||!enabled)return;
  let text=j.text.trim(),match=wake.exec(text);
  const words=s=>s.toLowerCase().replace(/[^a-z0-9 ]/g,'').replace(/\s+/g,' ').trim();
  if(audio && text.length>5 && words(spokenText).includes(words(text)))return;
  if(!capturing){if(!match)return;listen();text=text.slice(match.index+match[0].length);}
  else if(match)text=text.slice(match.index+match[0].length);
  if(text){lastText=text;$('liveTranscript').textContent=text;$('speechDone').disabled=false;}
  // Stop/abort remains immediate. Ordinary commands require explicit approval of the displayed text.
  if(text&&isStop(text)){await submit(text);return;}
  if(final&&lastVoice===voiceAt){reviewing=true;$('speechReviewStatus').textContent='Review your command. Click Done to run it, or Redo to record again.';}
 }catch(e){status('Recognition: '+e.message);}finally{inference=false;}
}
async function mute(){enabled=false;revision++;finishListening();window.stopVoice();
 processor?.disconnect();source?.disconnect();stream?.getTracks().forEach(t=>t.stop());if(context)await context.close();context=null;
 releaseOwnership?.();releaseOwnership=null;owner=false;$('enableVoice').textContent='Enable always-on voice';$('recordVoice').disabled=true;status('Voice muted. Typing remains available.');}
async function enable(){
 if(enabled){await mute();return;}
 if(!navigator.locks){status('This browser needs Web Locks support for single-tab voice ownership.');return;}
 $('enableVoice').disabled=true;
 navigator.locks.request('vr4-dashboard-voice',{ifAvailable:true},async lock=>{
  if(!lock){status('Voice is active in another dashboard tab.');$('enableVoice').disabled=false;return;}
  owner=true;
  try{
   stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,channelCount:1}});
   context=new AudioContext();await context.resume();
   const r=await fetch('/api/speech/enable',{method:'POST'});if(!r.ok)throw Error('Could not enable speech models');
   enabled=true;source=context.createMediaStreamSource(stream);processor=context.createScriptProcessor(4096,1,1);
   processor.onaudioprocess=e=>{if(!enabled||reviewing)return;const input=e.inputBuffer.getChannelData(0),step=context.sampleRate/16000;
    const pcm=new Float32Array(Math.floor(input.length/step));let power=0;
    for(let i=0;i<pcm.length;i++){pcm[i]=input[Math.floor(i*step)];power+=pcm[i]*pcm[i];}
    if(Math.sqrt(power/pcm.length)>.008)lastVoice=performance.now();
    chunks.push(pcm);size+=pcm.length;const limit=(capturing?30:6)*16000;
    while(size>limit&&chunks.length>1)size-=chunks.shift().length;
   };source.connect(processor);processor.connect(context.destination);
   $('enableVoice').textContent='Mute voice';$('enableVoice').disabled=false;
   const ownership=new Promise(resolve=>{releaseOwnership=resolve;});
   (async()=>{while(enabled){try{speechReady=await(await fetch('/api/speech')).json();
    $('speakProgress').disabled=speechReady.tts!=='ready';$('recordVoice').disabled=speechReady.stt!=='ready';
    if(!capturing)status(speechReady.stt==='ready'?'Listening for Hey robot.':('Local speech: '+speechReady.stt+' '+(speechReady.error||'')));
   }catch(e){status('Speech connection unavailable');}await sleep(1500);}})();
   await ownership;
  }catch(e){await mute();status('Voice could not start: '+e.message);$('enableVoice').disabled=false;}
 });
}
$('enableVoice').onclick=enable;
$('recordVoice').textContent='Speak task now';$('recordVoice').onclick=()=>{if(enabled){clearAudio();listen();}};
(async()=>{while(!ended){await recognize();await sleep(650);}})();

function display(p){
 lastPresentation=p;$('executionCaption').textContent=p.text;
 if(p.terminal){viewGeneration++;$('executionOverlay').hidden=true;status(p.text);return;}
 $('executionOverlay').hidden=false;const generation=++viewGeneration;$('executionFeeds').replaceChildren();
 const names=p.view==='pick'?[cams[1],'policy']: [p.view==='wrist'?cams[1]:cams[0]];
 for(const name of names){const fig=document.createElement('figure'),img=document.createElement('img'),cap=document.createElement('figcaption');
  img.alt=name==='policy'?'Processed SAM3 policy view':name;cap.textContent=img.alt;fig.append(img,cap);$('executionFeeds').append(fig);
  (async()=>{let url;while(generation===viewGeneration&&!ended){
   try{let camera=name,meta='';if(name==='policy'){const response=await fetch('/api/policy-view');const j=await response.json();if(!response.ok)throw Error(j.error);camera=j.camera;meta=' · '+j.target+' · '+j.view+(j.demo?' · DEMO placeholder':'');}
    const r=await fetch('/api/camera/'+encodeURIComponent(camera),{cache:'no-store'});if(!r.ok)throw Error((await r.json()).error);
    const blob=await r.blob();if(generation!==viewGeneration)break;const next=URL.createObjectURL(blob);img.src=next;if(url)URL.revokeObjectURL(url);url=next;
    img.style.opacity='1';cap.textContent=(name==='policy'?'SAM3 policy input':camera)+meta+' · '+new Date().toLocaleTimeString();
   }catch(e){cap.textContent=img.alt+' · unavailable: '+e.message;img.style.opacity='.3';}await sleep(400);
  }if(url)URL.revokeObjectURL(url);})();
 }
}
window.interactionEvent=(m,replay)=>{
 if(m.kind==='snapshot'){cams=m.cameras||cams;busy=m.busy;
  if(m.latest?.presentation&&busy)display(m.latest.presentation);return;}
 if(m.kind==='mission'){busy=m.busy;if(!busy)$('listeningOverlay').hidden=true;}
 if(m.kind==='manual'){busy=m.busy;status(m.manual.message);if(m.manual.status==='failed'){window.stopVoice();say('Process failed.');}}
 if(m.kind==='presentation'&&!replay){
  if(seen.has(m.id))return;seen.add(m.id);if(seen.size>1000)seen.delete(seen.values().next().value);
  display(m);if(m.terminal&&m.stage!=='done')window.stopVoice();
  say(m.speech || (['failed','incomplete'].includes(m.stage)?'Process failed.':m.text));
 }
 if(m.kind==='event'&&m.event==='grasp_check'&&m.data.image){
  const fig=document.createElement('figure'),img=document.createElement('img'),cap=document.createElement('figcaption');
  img.src='/'+m.data.image.replaceAll('\\','/');img.alt='Frame used for grasp verification';cap.textContent=img.alt;fig.append(img,cap);
  if(lastPresentation?.stage==='inspect'||lastPresentation?.stage==='confirmed')$('executionFeeds').append(fig);
 }
};
$('overlayAbort').onclick=()=>$('abort').click();$('showDashboard').onclick=()=>{$('executionOverlay').hidden=true;};
document.addEventListener('keydown',e=>{if(e.key==='Escape'){finishListening();if(busy)$('abort').click();}});
window.addEventListener('pagehide',()=>{ended=true;viewGeneration++;mute();});
})();
