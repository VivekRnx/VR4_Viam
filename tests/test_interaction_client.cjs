// Execute the actual client with synthetic audio and DOM; no robot or browser speech API.
const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
const elements=new Map(),events={},orders=[],spoken=[];
let transcript='place ball',processor,stopped=false;
function element(){return {hidden:true,checked:true,disabled:false,textContent:'',children:[],style:{},
 append(...children){this.children.push(...children);},replaceChildren(){this.children=[];},
 click(){return this.onclick?.();}};}
const get=id=>{if(!elements.has(id))elements.set(id,element());return elements.get(id);};
const document={getElementById:get,createElement:element,addEventListener(){}};
const locks={async request(name,options,callback){return callback({name});}};
class AudioContext {sampleRate=16000;resume(){return Promise.resolve();}close(){return Promise.resolve();}
 createMediaStreamSource(){return {connect(){},disconnect(){}};}
 createScriptProcessor(){processor={connect(){},disconnect(){}};return processor;}}
class Audio {play(){setTimeout(()=>this.onended?.(),1);return Promise.resolve();}pause(){}dispatchEvent(){this.onended?.();}}
const sandbox={document,navigator:{locks,mediaDevices:{async getUserMedia(){return {getTracks:()=>[{stop(){stopped=true;}}]};}}},
 AudioContext,Audio,performance,Float32Array,ArrayBuffer,DataView,URL,Event,crypto:require('node:crypto').webcrypto,setTimeout,
 window:{addEventListener(name,fn){events[name]=fn;}},
 async fetch(url,options){
  if(url==='/api/speech'||url==='/api/speech/enable')return new Response(JSON.stringify({stt:'ready',tts:'ready'}));
  if(url==='/api/speech/transcribe')return new Response(JSON.stringify({text:transcript}));
  if(url==='/api/order'){orders.push(JSON.parse(options.body));return new Response(JSON.stringify({ok:true,mission:1}));}
  if(url==='/api/speech/synthesize'){spoken.push(JSON.parse(options.body).text);return new Response(new Uint8Array(44));}
  return new Response(JSON.stringify({error:'no test camera'}),{status:503});
 }};
vm.createContext(sandbox);vm.runInContext(fs.readFileSync('orchestrator/dashboard/interaction.js','utf8'),sandbox);
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const sample=()=>processor.onaudioprocess({inputBuffer:{getChannelData:()=>new Float32Array(4096).fill(.05)}});
(async()=>{
 await get('enableVoice').click();await sleep(50);sample();await sleep(800);
 assert.equal(orders.length,0,'No wake word means no mission');
 transcript='Hey robot, place the ball in the box and pack it';sample();await sleep(800);
 assert.equal(get('listeningOverlay').hidden,false);assert.match(get('liveTranscript').textContent,/place the ball/);
 await sleep(1600);assert.equal(orders.length,0,'Silence must not submit a command');
 assert.equal(get('listeningOverlay').hidden,false,'Transcript remains available for review');
 await get('speechRedo').click();assert.equal(get('liveTranscript').textContent,'');assert.equal(get('speechDone').disabled,true);
 transcript='place the cap in the box';sample();await sleep(800);
 assert.match(get('liveTranscript').textContent,/place the cap/);
 const reviewed=get('liveTranscript').textContent;
 await get('speechDone').click();await get('speechDone').click();await sleep(100);
 assert.equal(orders.length,1);assert.equal(orders[0].text,reviewed);assert.ok(orders[0].request_id);
 assert.equal(get('listeningOverlay').hidden,true);
 const p={kind:'presentation',id:'1:1',stage:'pick',view:'pick',text:'Picking ball.'};
 sandbox.window.interactionEvent(p,false);sandbox.window.interactionEvent(p,false);await sleep(50);
 assert.equal(get('executionFeeds').children.length,2);assert.deepEqual(spoken,['Picking ball.']);
 sandbox.window.interactionEvent({kind:'presentation',id:'1:2',stage:'inspect',view:'overview',text:'Checking if ball has been picked.'},false);
 assert.equal(get('executionFeeds').children.length,1);
 await get('enableVoice').click();assert.ok(stopped);assert.match(get('voiceStatus').textContent,/muted/);
 events.pagehide();console.log('PASS: wake detection, transcript review without auto-submit, Redo clearing, Done submits reviewed text once, policy/inspection views, deduplicated narration, microphone mute.');
})().catch(e=>{events.pagehide();console.error(e);process.exitCode=1;});
