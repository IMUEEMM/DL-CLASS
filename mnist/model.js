// Original 2-convolution MNIST CNN. Layout matches the submitted PyTorch state_dict (NCHW).
function predict(x){
 let cursor=0;
 function take(n){const a=W.subarray(cursor,cursor+n);cursor+=n;return a}
 function block(input,n,cin,cout){
  const w=take(cin*cout*9),b=take(cout),S=n+2,area=S*S;
  const z=new Float32Array(area*cin),out=new Float32Array(cout*n*n/4);
  for(let i=0;i<cin;i++)for(let j=0;j<n;j++)z.set(input.subarray((i*n+j)*n,(i*n+j+1)*n),i*area+(j+1)*S+1);
  for(let o=0;o<cout;o++)for(let y=0;y<n;y++)for(let x=0;x<n;x++){
   let v=b[o],a=(y+1)*S+x+1,k=o*cin*9;
   for(let i=0;i<cin;i++,a+=area,k+=9)
    v+=z[a-S-1]*w[k]+z[a-S]*w[k+1]+z[a-S+1]*w[k+2]+z[a-1]*w[k+3]+z[a]*w[k+4]+z[a+1]*w[k+5]+z[a+S-1]*w[k+6]+z[a+S]*w[k+7]+z[a+S+1]*w[k+8];
   const q=(o*n/2+(y>>1))*n/2+(x>>1);
   if(v>out[q])out[q]=v;
  }
  return out
 }
 function dense(input,n,relu){
  const w=take(input.length*n),b=take(n),out=new Float32Array(n);
  for(let o=0;o<n;o++){
   let v=b[o],j=input.length*o;
   for(let i=0;i<input.length;i++)v+=w[j+i]*input[i];
   out[o]=relu?Math.max(0,v):v
  }
  return out
 }
 const logits=dense(dense(block(block(x,28,1,32),14,32,64),128,true),10,false);
 const m=Math.max(...logits),pr=Array.from(logits,t=>Math.exp(t-m)),total=pr.reduce((a,b)=>a+b,0);
 return pr.map((v,i)=>({i,p:v/total})).sort((a,b)=>b.p-a.p)
}
