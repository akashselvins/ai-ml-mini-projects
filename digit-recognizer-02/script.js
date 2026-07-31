// ---------- 1. DATA: hand-built 8x8 digit templates ----------
const templates = {
  0:["01111000","10000100","10000100","10000100","10000100","10000100","10000100","01111000"],
  1:["00110000","01110000","00110000","00110000","00110000","00110000","00110000","01111000"],
  2:["01111000","10000100","00000100","00001000","00010000","00100000","01000000","11111100"],
  3:["11111000","00000100","00000100","00111000","00000100","00000100","10000100","01111000"],
  4:["00001000","00011000","00101000","01001000","10001000","11111100","00001000","00001000"],
  5:["11111100","10000000","10000000","11111000","00000100","00000100","10000100","01111000"],
  6:["00111000","01000000","10000000","11111000","10000100","10000100","10000100","01111000"],
  7:["11111100","00000100","00001000","00010000","00100000","00100000","00100000","00100000"],
  8:["01111000","10000100","10000100","01111000","10000100","10000100","10000100","01111000"],
  9:["01111000","10000100","10000100","10000100","01111100","00000100","00000100","01111000"]
};
function toFlat(rows){ return rows.join("").split("").map(Number); }
function noisy(base, flips){
  const arr = base.slice();
  for(let i=0;i<flips;i++){
    const idx = Math.floor(Math.random()*64);
    arr[idx] = arr[idx]?0:1;
  }
  return arr;
}
function buildDataset(){
  const X=[], Y=[];
  for(let d=0; d<10; d++){
    const base = toFlat(templates[d]);
    for(let v=0; v<16; v++){
      X.push(v===0?base:noisy(base, 1+Math.floor(Math.random()*3)));
      const onehot = new Array(10).fill(0); onehot[d]=1;
      Y.push(onehot);
    }
  }
  return {X,Y};
}

// ---------- 2. TENSOR OPS (plain arrays as tensors) ----------
function matMul(A,B){ // A: m x n, B: n x p
  const m=A.length, n=B.length, p=B[0].length;
  const out = Array.from({length:m},()=>new Array(p).fill(0));
  for(let i=0;i<m;i++)
    for(let k=0;k<n;k++){
      const a=A[i][k]; if(a===0) continue;
      for(let j=0;j<p;j++) out[i][j]+=a*B[k][j];
    }
  return out;
}
function addBias(A,b){ return A.map(row=>row.map((v,j)=>v+b[j])); }
function transpose(A){ return A[0].map((_,j)=>A.map(row=>row[j])); }
function relu(A){ return A.map(row=>row.map(v=>Math.max(0,v))); }
function reluDeriv(A){ return A.map(row=>row.map(v=>v>0?1:0)); }
function softmaxRows(A){
  return A.map(row=>{
    const m=Math.max(...row);
    const ex=row.map(v=>Math.exp(v-m));
    const s=ex.reduce((a,b)=>a+b,0);
    return ex.map(v=>v/s);
  });
}
function randMat(r,c,scale){
  return Array.from({length:r},()=>Array.from({length:c},()=>(Math.random()*2-1)*scale));
}

// ---------- 3-5. NETWORK: forward pass, loss, backprop/optimizer ----------
const IN=64, HID=12, OUT=10, LR=0.6, EPOCHS=250;
let W1 = randMat(IN,HID,0.3), b1=new Array(HID).fill(0);
let W2 = randMat(HID,OUT,0.3), b2=new Array(OUT).fill(0);
let trained=false;

function forward(X){
  const z1 = addBias(matMul(X,W1), b1);
  const a1 = relu(z1);
  const z2 = addBias(matMul(a1,W2), b2);
  const a2 = softmaxRows(z2);
  return {z1,a1,z2,a2};
}
function crossEntropy(a2, Y){
  let loss=0;
  for(let i=0;i<a2.length;i++)
    for(let j=0;j<a2[i].length;j++)
      if(Y[i][j]===1) loss -= Math.log(Math.max(a2[i][j],1e-9));
  return loss/a2.length;
}
function trainStep(X,Y){
  const m=X.length;
  const {z1,a1,a2} = forward(X);
  const loss = crossEntropy(a2,Y);

  // dz2 = a2 - Y  (softmax + cross-entropy gradient)
  const dz2 = a2.map((row,i)=>row.map((v,j)=>v-Y[i][j]));
  const a1T = transpose(a1);
  const dW2 = matMul(a1T, dz2).map(row=>row.map(v=>v/m));
  const db2 = new Array(OUT).fill(0);
  dz2.forEach(row=>row.forEach((v,j)=>db2[j]+=v/m));

  const W2T = transpose(W2);
  const da1 = matMul(dz2, W2T);
  const rd = reluDeriv(z1);
  const dz1 = da1.map((row,i)=>row.map((v,j)=>v*rd[i][j]));
  const XT = transpose(X);
  const dW1 = matMul(XT, dz1).map(row=>row.map(v=>v/m));
  const db1 = new Array(HID).fill(0);
  dz1.forEach(row=>row.forEach((v,j)=>db1[j]+=v/m));

  // optimizer: vanilla gradient descent update
  W1 = W1.map((row,i)=>row.map((v,j)=>v-LR*dW1[i][j]));
  W2 = W2.map((row,i)=>row.map((v,j)=>v-LR*dW2[i][j]));
  b1 = b1.map((v,j)=>v-LR*db1[j]);
  b2 = b2.map((v,j)=>v-LR*db2[j]);
  return loss;
}

// ---------- UI wiring ----------
const gridEl = document.getElementById('canvasGrid');
let pixels = new Array(64).fill(0);
let drawing = false;
for(let i=0;i<64;i++){
  const c=document.createElement('div');
  c.className='cell';
  c.dataset.i=i;
  c.addEventListener('mousedown',()=>{drawing=true; togglePixel(i,1);});
  c.addEventListener('mouseenter',()=>{if(drawing) togglePixel(i,1);});
  gridEl.appendChild(c);
}
document.addEventListener('mouseup',()=>drawing=false);
function togglePixel(i,val){
  pixels[i]=val;
  gridEl.children[i].classList.toggle('on', val===1);
}
document.getElementById('clearBtn').onclick=()=>{
  pixels=new Array(64).fill(0);
  [...gridEl.children].forEach(c=>c.classList.remove('on'));
  document.getElementById('predictStat').textContent = trained ? 'Draw a digit, then predict.' : 'Train the network first.';
};

function setStage(name){
  document.querySelectorAll('.pstep').forEach(p=>p.classList.toggle('active', p.dataset.s===name));
}

// loss chart
function drawLossChart(history){
  const svg=document.getElementById('lossChart');
  const w=320,h=140,pad=24;
  const maxL = Math.max(...history, 0.1);
  let pts = history.map((v,i)=>{
    const x = pad + (i/(history.length-1||1))*(w-pad*1.5);
    const y = h-pad - (v/maxL)*(h-pad*1.6);
    return `${x},${y}`;
  }).join(' ');
  svg.innerHTML = `
    <line x1="${pad}" y1="${h-pad}" x2="${w-8}" y2="${h-pad}" stroke="#262c3d"/>
    <line x1="${pad}" y1="10" x2="${pad}" y2="${h-pad}" stroke="#262c3d"/>
    <polyline points="${pts}" fill="none" stroke="#4fd1c5" stroke-width="2"/>
    <text x="${pad}" y="12" class="barlabel">loss</text>
    <text x="${w-40}" y="${h-8}" class="barlabel">epoch</text>
  `;
}

function drawProbChart(probs){
  const svg=document.getElementById('probChart');
  const w=320,h=150,pad=22,barW=(w-pad*2)/10;
  let bars='';
  const maxIdx = probs.indexOf(Math.max(...probs));
  for(let i=0;i<10;i++){
    const bh = probs[i]*(h-pad*2);
    const x = pad + i*barW;
    const y = h-pad-bh;
    const color = i===maxIdx ? '#f6ad55' : '#2a3145';
    bars += `<rect x="${x+3}" y="${y}" width="${barW-6}" height="${bh}" rx="3" fill="${color}"/>
             <text x="${x+barW/2}" y="${h-6}" text-anchor="middle" class="barlabel">${i}</text>`;
  }
  svg.innerHTML = bars;
}

function drawNeurons(activations){
  const row = document.getElementById('neuronRow');
  row.innerHTML='';
  const maxA = Math.max(...activations, 0.01);
  activations.forEach(a=>{
    const d=document.createElement('div');
    d.className='neuron';
    const intensity = Math.min(1, a/maxA);
    d.style.background = `rgba(246,173,85,${0.15+0.85*intensity})`;
    d.style.boxShadow = intensity>0.05 ? `0 0 ${6+10*intensity}px rgba(246,173,85,${0.6*intensity})` : 'none';
    row.appendChild(d);
  });
}

document.getElementById('trainBtn').onclick = async ()=>{
  setStage('data');
  const btn = document.getElementById('trainBtn');
  btn.disabled = true;
  const {X,Y} = buildDataset();
  await sleep(150);
  setStage('tensor'); await sleep(150);
  setStage('forward'); await sleep(150);
  setStage('loss'); await sleep(150);
  setStage('optim');

  const history=[];
  for(let e=0;e<EPOCHS;e++){
    const loss = trainStep(X,Y);
    if(e%5===0 || e===EPOCHS-1){
      history.push(loss);
      drawLossChart(history);
      document.getElementById('trainStat').textContent = `epoch ${e+1}/${EPOCHS} — loss ${loss.toFixed(4)}`;
      if(e%25===0) await sleep(0); // let UI paint
    }
  }
  setStage('epoch');
  trained = true;
  btn.disabled = false;
  document.getElementById('trainStat').textContent = `Done — final loss ${history[history.length-1].toFixed(4)}. Try predicting!`;
  document.getElementById('predictStat').textContent = 'Draw a digit, then predict.';
};

document.getElementById('predictBtn').onclick = ()=>{
  if(!trained){
    document.getElementById('predictStat').textContent = 'Train the network first — click "Train Model".';
    return;
  }
  setStage('predict');
  const {a1,a2} = forward([pixels]);
  const probs = a2[0];
  drawProbChart(probs);
  drawNeurons(a1[0]);
  const pred = probs.indexOf(Math.max(...probs));
  const conf = (probs[pred]*100).toFixed(1);
  document.getElementById('predictStat').textContent = `Prediction: ${pred}  (${conf}% confidence)`;
};

function sleep(ms){ return new Promise(r=>setTimeout(r,ms)); }

// init empty charts
drawLossChart([0.1,0.1]);
drawProbChart(new Array(10).fill(0.1));
drawNeurons(new Array(HID).fill(0));
