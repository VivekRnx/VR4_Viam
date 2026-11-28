// Optional local voice, continuous cameras, and flap tracking.
(() => {
const el = id => document.getElementById(id);
const voiceStatus = text => { el('voiceStatus').textContent = text; };
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
let cameraNames = '', closed = false;
window.setupCameras = (names, demo) => {
  el('cameraMode').textContent = demo ? '— demo stills' : '— live snapshots';
  if (JSON.stringify(names) === cameraNames) return;
  cameraNames = JSON.stringify(names);
  el('cameras').replaceChildren();
  for (const name of names || []) {
    const figure = document.createElement('figure'), img = document.createElement('img'), caption = document.createElement('figcaption');
    img.alt = name; caption.textContent = name + ': waiting'; figure.append(img, caption); el('cameras').append(figure);
    (async () => { let url;
      while (!closed && figure.isConnected) {
        if (!document.hidden) {
          try {
            let tracking = name === names[0] && el('trackFlaps').checked, trackingFailed=false;
            let response = await fetch(tracking ? '/api/flaps' : '/api/camera/' + encodeURIComponent(name), {cache:'no-store'});
            if(tracking && !response.ok) {
              const failure=await response.json();el('flapStatus').textContent='Flap tracking unavailable: '+failure.error;
              tracking=false;trackingFailed=true;
              response=await fetch('/api/camera/'+encodeURIComponent(name),{cache:'no-store'});
            }
            if (!response.ok) throw Error((await response.json()).error);
            if (tracking) {
              const result=await response.json();img.src=result.image;
              el('flapStatus').textContent=Object.entries(result.flaps).map(([side,f])=>side+': '+(f.state==='candidate'?'outline detected':'unknown')).join(' · ');
              if(url) URL.revokeObjectURL(url);url=null;
            } else {
              const next = URL.createObjectURL(await response.blob()); img.src = next;
              if (url) URL.revokeObjectURL(url); url = next;
              if(name===names[0] && !trackingFailed) el('flapStatus').textContent='Flap tracking off.';
            }
            caption.textContent = name + (demo ? ' · demo still · ' : ' · updated ') + new Date().toLocaleTimeString();
            img.style.opacity = '1';
          } catch(e) { caption.textContent = name + ' · unavailable: ' + e.message; img.style.opacity = '.35'; }
        }
        await sleep(500);
      }
      if (url) URL.revokeObjectURL(url);
    })();
  }
};
window.addEventListener('pagehide',()=>{closed=true;});
})();
