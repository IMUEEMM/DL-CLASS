/* ============================================================
 * DepthInfer —— 与 train_depth.py 完全同构的浏览器深度推理引擎
 * 输入：RGB 图像 -> 提取 6 通道线索 -> U-Net 式 CNN -> 深度图(64x64)
 * 权重来自 model_depth.js (window.DEPTH_MODEL)
 * ============================================================ */
(function(global){
'use strict';
const N=64;

/* ---------- 1. 线索特征提取（对齐 Python extract_features） ---------- */
function extractFeatures(img){
  // img: {data: Uint8ClampedArray, width, height}  任意尺寸，先采样到 64x64
  const c=document.createElement('canvas');c.width=N;c.height=N;
  const ctx=c.getContext('2d',{willReadFrequently:true});
  ctx.fillStyle='#000';ctx.fillRect(0,0,N,N);
  const s=Math.min(img.width,img.height);
  ctx.drawImage(img,(img.width-s)/2,(img.height-s)/2,s,s,0,0,N,N);
  const d=ctx.getImageData(0,0,N,N).data;
  // 亮度
  const L=new Float32Array(N*N);
  for(let i=0;i<N*N;i++)L[i]=(d[i*4]*.299+d[i*4+1]*.587+d[i*4+2]*.114)/255;
  const g=(arr,y,x)=>arr[Math.max(0,Math.min(N-1,y))*N+Math.max(0,Math.min(N-1,x))];
  // 6 通道
  const F=[new Float32Array(N*N),new Float32Array(N*N),new Float32Array(N*N),
           new Float32Array(N*N),new Float32Array(N*N),new Float32Array(N*N)];
  const SC2=Math.SQRT2;
  for(let y=0;y<N;y++)for(let x=0;x<N;x++){
    const i=y*N+x;
    // 3x3 均值
    let m=0;for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++)m+=g(L,y+dy,x+dx);m/=9;
    // Sobel 梯度
    let gx=0,gy=0;
    for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
      const wx=[-1,0,1][dy+1], wy=[-1,0,1][dx+1], v=g(L,y+dy,x+dx);
      gx+=wx*v; gy+=wy*v;
    }
    const yy=(y+.5)/N, xx=(x+.5)/N;
    F[0][i]=Math.pow(L[i],2.2);
    F[1][i]=Math.min(1,Math.abs(L[i]-m)*4);
    F[2][i]=Math.min(1,Math.sqrt(gx*gx+gy*gy)*.5);
    F[3][i]=yy;
    const xs=(xx-.5)*2, ys=(yy-.5)*2, r=Math.sqrt(xs*xs+ys*ys)/SC2;
    F[4][i]=1-Math.min(1,Math.max(0,r));
    F[5][i]=m;
  }
  // 展平为通道优先 (6*N*N)
  const out=new Float32Array(6*N*N);
  for(let c=0;c<6;c++)out.set(F[c],c*N*N);
  return out;
}

/* ---------- 2. 卷积层（same padding, edge, 展平权重） ---------- */
// input: (C,H,W) 通道优先; Wt: 展平 ((co*CI+ci)*k+ky)*k+kx; b: bias
function conv2d(input,CI,CO,H,Wd,Wt,b,relu){
  const out=new Float32Array(CO*H*Wd), k=3;
  for(let co=0;co<CO;co++){
    const bo=co*CI*k*k, ob=co*H*Wd, bias=b[co];
    for(let y=0;y<H;y++)for(let x=0;x<Wd;x++){
      let s=bias;
      for(let ci=0;ci<CI;ci++){
        const ib=ci*H*Wd, wb=bo+ci*k*k;
        for(let ky=0;ky<k;ky++)for(let kx=0;kx<k;kx++){
          const yy=y+ky-1, xx=x+kx-1;
          // 与 Python im2col 一致：越界补 0（zero padding）
          if(yy>=0&&yy<H&&xx>=0&&xx<Wd) s+=input[ib+yy*Wd+xx]*Wt[wb+ky*k+kx];
        }
      }
      out[ob+y*Wd+x]=relu?Math.max(0,s):s;
    }
  }
  return out;
}

/* ---------- 3. 最大池化 2x2 ---------- */
function maxpool2x(input,C,H,Wd){
  const Ho=H>>1, Wo=Wd>>1, out=new Float32Array(C*Ho*Wo);
  for(let c=0;c<C;c++)for(let y=0;y<Ho;y++)for(let x=0;x<Wo;x++){
    let mx=-Infinity;
    for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++){
      const v=input[c*H*Wd+(y*2+dy)*Wd+(x*2+dx)];
      if(v>mx)mx=v;
    }
    out[c*Ho*Wo+y*Wo+x]=mx;
  }
  return out;
}

/* ---------- 4. 最近邻上采样 2x ---------- */
function upsample2x(input,C,H,Wd){
  const Ho=H*2, Wo=Wd*2, out=new Float32Array(C*Ho*Wo);
  for(let c=0;c<C;c++)for(let y=0;y<H;y++)for(let x=0;x<Wd;x++){
    const v=input[c*H*Wd+y*Wd+x], ob=c*Ho*Wo;
    out[ob+(y*2)*Wo+x*2]=v; out[ob+(y*2)*Wo+x*2+1]=v;
    out[ob+(y*2+1)*Wo+x*2]=v; out[ob+(y*2+1)*Wo+x*2+1]=v;
  }
  return out;
}

/* ---------- 5. 完整前向（对齐 Net.forward） ---------- */
function predict(features64){
  const M=global.DEPTH_MODEL;
  if(!M)throw new Error('model_depth.js 未加载');
  const L=M.layers;
  // 2x2 maxpool: 6*64*64 -> 6*32*32
  let x=maxpool2x(features64,6,64,64);          // (6,32,32)
  // Conv 6->16 @32x32 + ReLU
  let h1=conv2d(x,6,16,32,32,L.c1.W,L.c1.b,true);
  // Conv 16->16 @32x32 + ReLU
  let h2=conv2d(h1,16,16,32,32,L.c2.W,L.c2.b,true);
  // UpSample 2x -> 16*64*64
  let up=upsample2x(h2,16,32,32);
  // Conv 16->8 @64x64 + ReLU
  let h3=conv2d(up,16,8,64,64,L.c3.W,L.c3.b,true);
  // Conv 8->1 @64x64 (no relu) + Sigmoid
  let o=conv2d(h3,8,1,64,64,L.c4.W,L.c4.b,false);
  const depth=new Float32Array(N*N);
  for(let i=0;i<N*N;i++)depth[i]=1/(1+Math.exp(-Math.max(-20,Math.min(20,o[i]))));
  return depth;
}

// 从 <img>/<video>/canvas 直接预测，返回 Float32Array(64*64)
function fromImage(img){ return predict(extractFeatures(img)); }

global.DepthInfer={N,extractFeatures,predict,fromImage};
})(window);
