// Browser implementation for the submitted two-class YOLO11n network.
// Inputs are RGB in [0,1]. Conv and batch normalization were fused offline.
const unpackHalf = data => {
 const bytes=atob(data),a=new Float32Array(bytes.length/2);
 for(let i=0;i<a.length;i++){
  const bits=bytes.charCodeAt(2*i) | bytes.charCodeAt(2*i+1)<<8,exp=(bits>>10)&31,m=bits&1023;
  a[i]=(bits&32768?-1:1)*(exp?(1024+m)*2**(exp-25):m*2**-24);
 }
 return a;
};
let kernels;
function network(image){
 if(!kernels){
  kernels={};
  for(const [key,[shape,stride,dw,act,b64,bias]] of Object.entries(window.guardParams)){
   kernels[key]=[tf.tensor4d(unpackHalf(b64),shape),tf.tensor1d(bias),stride,dw,act];
  }
  window.guardParams=null;
 }
 return tf.tidy(()=>{
  const C=(x,key)=>{
   const [w,b,s,dw,act]=kernels[key],pad=(w.shape[0]-1)/2;
   const z=(dw?tf.depthwiseConv2d(x,w,s,pad):tf.conv2d(x,w,s,pad)).add(b);
   return act?tf.sigmoid(z).mul(z):z;
  };
  const cat=a=>tf.concat(a,3);
  function unit(x,p){return x.add(C(C(x,p+'.cv1'),p+'.cv2'))}
  function c3(x,p){
   const first=C(x,p+'.cv1'),second=C(x,p+'.cv2');
   return C(cat([unit(unit(first,p+'.m.0'),p+'.m.1'),second]),p+'.cv3');
  }
  function block(x,p){
   const [a,b]=tf.split(C(x,p+'.cv1'),2,3);
   const branch=[6,8,22].includes(p)?c3:unit;
   return C(cat([a,b,branch(b,p+'.m.0')]),p+'.cv2');
  }
  function pyramid(x){
   const a=C(x,'9.cv1'), pool=t=>tf.maxPool(t,5,1,'same'),b=pool(a),c=pool(b);
   return C(cat([a,b,c,pool(c)]),'9.cv2');
  }
  function psa(x){
   const [a,b]=tf.split(C(x,'10.cv1'),2,3),p='10.m.0.',size=b.shape[1],n=size*size;
   const qkv=C(b,p+'attn.qkv').reshape([1,n,2,128]).transpose([0,2,1,3]);
   const [q,k,v]=tf.split(qkv,[32,32,64],3);
   const prob=tf.softmax(tf.matMul(q,k,false,true).mul(1/Math.sqrt(32)));
   const grid=t=>t.transpose([0,2,1,3]).reshape([1,size,size,128]);
   const out=grid(tf.matMul(prob,v)).add(C(grid(v),p+'attn.pe'));
   const y=b.add(C(out,p+'attn.proj'));
   return C(cat([a,y.add(C(C(y,p+'ffn.0'),p+'ffn.1'))]),'10.cv2');
  }
  const up=x=>tf.image.resizeNearestNeighbor(x,[2*x.shape[1],2*x.shape[2]]);
  let t=tf.browser.fromPixels(image).toFloat().mul(1/255).expandDims(0);
  for(let i of [0,1,2,3,4]) t=(i===2||i===4)?block(t,i):C(t,i);
  const m=block(C(t,5),6),l=psa(pyramid(block(C(m,7),8)));
  const y=block(cat([up(l),m]),13),small=block(cat([up(y),t]),16);
  const mid=block(cat([C(small,17),y]),19),big=block(cat([C(mid,20),l]),22);
  return [small,mid,big].map((f,i)=>{
   const p='23.cv2.'+i+'.',q='23.cv3.'+i+'.';
   const box=C(C(C(f,p+'0'),p+'1'),p+'2');
   let score=f;for(const h of ['0.0','0.1','1.0','1.1','2'])score=C(score,q+h);
   const dist=tf.softmax(box.reshape([-1,4,16])).mul(tf.range(0,16)).sum(2);
   return tf.concat([dist,tf.sigmoid(score.reshape([-1,2]))],1);
  });
 });
}
async function infer(image){
 const output=network(image),list=[];
 try{
  for(const [j,head] of output.entries()){
   const v=await head.data(),stride=8<<j,side=image.width/stride;
   for(let i=0;i<v.length;i+=6){
    const label=v[i+4]>v[i+5]?0:1,score=v[i+4+label];
    if(!Number.isFinite(score)||score<0.1)continue;
    const x=(i/6%side+.5)*stride,y=(Math.floor(i/6/side)+.5)*stride;
    const [left,top,right,bottom]=[x-v[i]*stride,y-v[i+1]*stride,x+v[i+2]*stride,y+v[i+3]*stride].map(c=>Math.min(1,Math.max(0,c/image.width)));
    if(right>left&&bottom>top)list.push({label,score,left,top,right,bottom,area:(right-left)*(bottom-top)});
   }
  }
 }finally{tf.dispose(output)}
 const out=[];
 for(const a of list.sort((a,b)=>b.score-a.score)){
  if(out.some(b=>{
   const overlap=Math.max(0,Math.min(a.right,b.right)-Math.max(a.left,b.left))*Math.max(0,Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top));
   return a.label===b.label&&overlap/(a.area+b.area-overlap)>.45;
  }))continue;
  out.push(a);if(out.length>=40)break;
 }
 return out;
}
