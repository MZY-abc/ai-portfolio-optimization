const http = require("http");
const fs = require("fs");
const path = require("path");

const PORT = Number(process.env.PORT || 8123);
const NL = String.fromCharCode(10);

function readKey(){
  if (process.env.DEEPSEEK_API_KEY) return process.env.DEEPSEEK_API_KEY.trim();
  try { return fs.readFileSync(path.join(__dirname, "api_key.txt"), "utf8").trim(); }
  catch(e){ return ""; }
}
const KEY = readKey();

// ---------- 线性代数 ----------
function dot(a,b){ var s=0; for(var i=0;i<a.length;i++) s+=a[i]*b[i]; return s; }
function matVec(M,x){ return M.map(function(r){return dot(r,x);}); }
function subVec(a,b){ return a.map(function(v,i){return v-b[i];}); }
function scaleVec(a,s){ return a.map(function(v){return v*s;}); }
function addVec(a,b){ return a.map(function(v,i){return v+b[i];}); }
function addMat(A,B){ return A.map(function(r,i){return r.map(function(v,j){return v+B[i][j];});}); }
function scaleMat(A,s){ return A.map(function(r){return r.map(function(v){return v*s;});}); }
function I3(){ return [[1,0,0],[0,1,0],[0,0,1]]; }

function solve(A,b){
  var n=b.length;
  var M=A.map(function(r,i){return r.slice().concat(b[i]);});
  for(var col=0;col<n;col++){
    var piv=col;
    for(var r=col+1;r<n;r++) if(Math.abs(M[r][col])>Math.abs(M[piv][col])) piv=r;
    var t=M[col]; M[col]=M[piv]; M[piv]=t;
    if(Math.abs(M[col][col])<1e-14) continue;
    for(var r=col+1;r<n;r++){
      var f=M[r][col]/M[col][col];
      for(var c=col;c<=n;c++) M[r][c]-=f*M[col][c];
    }
  }
  var x=new Array(n).fill(0);
  for(var i=n-1;i>=0;i--){
    var s=M[i][n];
    for(var j=i+1;j<n;j++) s-=M[i][j]*x[j];
    x[i]=(Math.abs(M[i][i])<1e-14)?0:s/M[i][i];
  }
  return x;
}

function projectSimplex(y){
  var s=y.slice().sort(function(a,b){return b-a;});
  var css=[]; var acc=0;
  for(var i=0;i<s.length;i++){ acc+=s[i]; css.push(acc-1); }
  var valid=s.map(function(si,i){return si-css[i]/(i+1)>0;});
  var j=0; for(var i=0;i<valid.length;i++) if(valid[i]) j=i;
  var thr=css[j]/(j+1);
  return y.map(function(yi){return Math.max(yi-thr,0);});
}

function eigen3(M){
  var A=M.map(function(r){return r.slice();});
  var n=3;
  for(var it=0;it<100;it++){
    var p=0,q=1,mx=Math.abs(A[0][1]);
    if(Math.abs(A[0][2])>mx){mx=Math.abs(A[0][2]);p=0;q=2;}
    if(Math.abs(A[1][2])>mx){mx=Math.abs(A[1][2]);p=1;q=2;}
    if(mx<1e-14) break;
    var app=A[p][p],aqq=A[q][q],apq=A[p][q];
    var theta=(aqq-app)/(2*apq);
    var sgn=(theta<0)?-1:1;
    var t=sgn/(Math.abs(theta)+Math.sqrt(theta*theta+1));
    var c=1/Math.sqrt(1+t*t),s=t*c;
    A[p][p]=c*c*app-2*s*c*apq+s*s*aqq;
    A[q][q]=s*s*app+2*s*c*apq+c*c*aqq;
    A[p][q]=0; A[q][p]=0;
    for(var k=0;k<n;k++){
      if(k===p||k===q) continue;
      var akp=A[k][p],akq=A[k][q];
      A[k][p]=c*akp-s*akq;
      A[k][q]=s*akp+c*akq;
      A[p][k]=A[k][p];
      A[q][k]=A[k][q];
    }
  }
  return [A[0][0],A[1][1],A[2][2]];
}

function matInv(Q){
  var cols=[];
  for(var i=0;i<3;i++){ var e=[0,0,0]; e[i]=1; cols.push(solve(Q,e)); }
  var R=[[],[],[]];
  for(var i=0;i<3;i++){ for(var j=0;j<3;j++){ R[i][j]=cols[j][i]; } }
  return R;
}

function makeModel(p){
  var Q=addMat(scaleMat(p.Sigma,p.gamma), scaleMat(I3(),p.lambda));
  var c=addVec(p.r, scaleVec(p.xold,p.lambda));
  function F(x){ return 0.5*dot(matVec(Q,x),x)-dot(c,x); }
  function grad(x){ return subVec(matVec(Q,x),c); }
  return {Q:Q,c:c,F:F,grad:grad};
}

function solveQP(Q,c){
  var best=null,bestF=Infinity;
  for(var mask=0;mask<8;mask++){
    var T=[];
    for(var i=0;i<3;i++) if(!(mask&(1<<i))) T.push(i);
    if(T.length===0) continue;
    var m=T.length;
    var A=[];
    for(var a=0;a<m;a++){ var row=[]; for(var ai=0;ai<m;ai++) row.push(Q[T[a]][T[ai]]); row.push(1); A.push(row); }
    var last=[]; for(var ai=0;ai<m;ai++) last.push(1); last.push(0); A.push(last);
    var bb=T.map(function(ti){return c[ti];}).concat(1);
    var sol=solve(A,bb);
    var xT=sol.slice(0,m);
    if(xT.some(function(v){return v<-1e-8;})) continue;
    var x=[0,0,0];
    T.forEach(function(ti,ai){ x[ti]=Math.max(0,xT[ai]); });
    var F=0.5*dot(matVec(Q,x),x)-dot(c,x);
    if(F<bestF){ bestF=F; best=x; }
  }
  return {xstar:best,Fstar:bestF};
}

function fmt(v){ return v.map(function(x){return Number(x).toFixed(6);}).join(", "); }
function fmtM(M){ return "["+M.map(function(r){return "["+fmt(r)+"]";}).join(", ")+"]"; }

function buildPrompt(st){
  var sys='You are a portfolio manager iteratively improving a 3-asset portfolio. Given your CURRENT portfolio weights and economic inputs, propose a TARGET portfolio that better balances expected return against risk. Remember the diversification principle: mixing less-correlated assets lowers portfolio risk, while concentrating in highly correlated assets raises it. Respond ONLY with a JSON object of exactly this form: {"weights":[w1,w2,w3],"reason":"one short sentence"} where each wi>=0 and w1+w2+w3=1.';
  var vols=st.Sigma.map(function(row,i){return Math.sqrt(Math.max(row[i],0));});
  var c12=st.Sigma[0][1]/(vols[0]*vols[1]);
  var c13=st.Sigma[0][2]/(vols[0]*vols[2]);
  var c23=st.Sigma[1][2]/(vols[1]*vols[2]);
  var user='CURRENT PORTFOLIO (adopted last step) x = ['+fmt(st.x)+']'
   +NL+'ECONOMIC INPUTS (business information only):'
   +NL+'Expected returns r = ['+fmt(st.r)+']'
   +NL+'Covariance matrix Sigma = '+fmtM(st.Sigma)
   +NL+'Risk summary: volatilities = ['+fmt(vols)+'], correlations rho12='+c12.toFixed(3)+', rho13='+c13.toFixed(3)+', rho23='+c23.toFixed(3)
   +NL+'Risk aversion gamma = '+st.gamma
   +NL+'Turnover penalty lambda = '+st.lambda
   +NL+'Previous holdings x_old = ['+fmt(st.xold)+']'
   +NL+'Constraints: long-only (wi>=0), fully invested (sum wi = 1).'
   +NL+'Propose your TARGET portfolio (best reallocation) as a mean-variance investor, and justify your choice in one sentence.';
  return [{role:"system",content:sys},{role:"user",content:user}];
}

function parseWeights(content){
  var obj;
  try { obj=JSON.parse(content); }
  catch(e1){
    var a=content.indexOf("{"), b=content.lastIndexOf("}");
    if(a>=0 && b>a){ obj=JSON.parse(content.slice(a,b+1)); }
    else { throw e1; }
  }
  var w=obj.weights;
  if(!Array.isArray(w)||w.length!==3||!w.every(function(v){return typeof v==="number"&&isFinite(v);})) throw new Error("weights invalid");
  return {weights:w, reason:(obj.reason||"")};
}

async function callLLM(messages, temperature, model){
  var body={model:model, messages:messages, temperature:temperature, max_tokens:1200};
  if(model!=="deepseek-reasoner") body.response_format={type:"json_object"};
  var resp=await fetch("https://api.deepseek.com/chat/completions",{
    method:"POST",
    headers:{"Content-Type":"application/json","Authorization":"Bearer "+KEY},
    body:JSON.stringify(body),
    signal:AbortSignal.timeout(60000)
  });
  var j=await resp.json();
  if(j.error) throw new Error(j.error.message||JSON.stringify(j.error));
  return j.choices[0].message.content;
}

async function run(params){
  var model=makeModel(params);
  var qp=solveQP(model.Q,model.c);
  var xstar=qp.xstar, Fstar=qp.Fstar;
  var ev=eigen3(model.Q); ev.sort(function(a,b){return a-b;});
  var mu=ev[0], L=ev[2];
  var eta=(params.eta>0)?params.eta:(1/L);
  var alpha=(typeof params.alpha==="number")?Math.max(0,Math.min(1,params.alpha)):0.5;
  var convTol=1e-6;
  var x=params.x0.slice();
  var traj=[x.slice()];
  var gaps=[model.F(x)];
  var records=[];
  var aiCount=0, acceptCount=0, certCount=0;
  var convergedAt=null;
  for(var k=0;k<params.maxIter;k++){
    var grad=model.grad(x);
    var Fx=model.F(x);
    var b=projectSimplex(subVec(x, scaleVec(grad,eta)));
    var Fb=model.F(b);
    var D=Fx-Fb;
    var a=null, Fa=Infinity, reason="", aValid=true;
    if(params.mode!=="baseline"){
      aiCount++;
      try{
        var st={x:x,r:params.r,Sigma:params.Sigma,gamma:params.gamma,lambda:params.lambda,xold:params.xold};
        var content=await callLLM(buildPrompt(st), params.temperature, params.model);
        var pr=parseWeights(content);
        var zRaw=pr.weights.map(function(v){return Math.max(0,Math.min(1,Number(v)));});
        var zProj=projectSimplex(zRaw);
        a=x.map(function(xi,i){return (1-alpha)*xi + alpha*zProj[i];});
        a=projectSimplex(a);
        Fa=model.F(a);
        reason=pr.reason;
        aValid=true;
      }catch(e){
        aValid=false; a=null; Fa=Infinity;
        reason="解析失败: "+String(e.message||e);
      }
    }
    var decision, xnext;
    if(params.mode==="baseline"){ decision="baseline"; xnext=b; }
    else if(params.mode==="pure_ai"){ decision=aValid?"ai":"ai_invalid"; xnext=aValid?a:x; }
    else {
      if(aValid && Fa<=Fb){ decision="accept"; acceptCount++; xnext=a; }
      else { decision="reject"; xnext=b; }
    }
    var S=(D>1e-12&&aValid)?((Fb-Fa)/D):null;
    if(S!==null && S>=params.beta) certCount++;
    records.push({k:k, x:x.slice(), a:a?a.slice():null, b:b.slice(), Fx:Fx, Fa:Fa, Fb:Fb, D:D, S:S, decision:decision, reason:reason, aValid:aValid});
    x=xnext;
    traj.push(x.slice());
    gaps.push(model.F(x));
    if((gaps[0]-Fstar)>0 && (model.F(x)-Fstar)<=(gaps[0]-Fstar)*convTol){ convergedAt=k; break; }
  }
  var F0=gaps[0];
  var R=gaps.map(function(v){return (v-Fstar)/(F0-Fstar);});
  var K=records.length;
  var finalGap=R[R.length-1];
  var firstHit=null; for(var i=0;i<R.length;i++){ if(R[i]<=1e-6){firstHit=i;break;} }
  var q=1-mu/L;
  var qA=Math.max(0,1-(mu/L)*(1+params.beta));
  var acceptRate=(aiCount>0)?acceptCount/aiCount:null;
  var certRate=(aiCount>0)?certCount/aiCount:null;
  var rho=(certRate!==null)?1-(mu/L)*(1+certRate*params.beta):null;
  var empRate=(K>0)?Math.pow(Math.max(finalGap,1e-300),1/K):null;
  return {
    params:params, xstar:xstar, Fstar:Fstar, mu:mu, L:L, q:q, qA:qA,
    traj:traj, R:R, records:records, finalGap:finalGap, firstHit:firstHit,
    acceptRate:acceptRate, certRate:certRate, rho:rho, empRate:empRate,
    aiCount:aiCount, acceptCount:acceptCount, certCount:certCount, keyLoaded:(KEY.length>0),
    convergedAt:convergedAt, alpha:alpha
  };
}

const server=http.createServer(async function(req,res){
  res.setHeader("Access-Control-Allow-Origin","*");
  res.setHeader("Access-Control-Allow-Headers","Content-Type");
  res.setHeader("Access-Control-Allow-Methods","GET,POST,OPTIONS");
  if(req.method==="OPTIONS"){ res.writeHead(204); res.end(); return; }
  var url=(req.url||"/").split("?")[0];
  if(url==="/api/health"){
    res.writeHead(200,{"Content-Type":"application/json"});
    res.end(JSON.stringify({ok:true,keyLoaded:(KEY.length>0),port:PORT}));
    return;
  }
  if(url==="/api/run" && req.method==="POST"){
    var body="";
    req.on("data",function(c){body+=c;});
    req.on("end",async function(){
      try{
        var params=JSON.parse(body);
        var out=await run(params);
        res.writeHead(200,{"Content-Type":"application/json"});
        res.end(JSON.stringify(out));
      }catch(e){
        res.writeHead(500,{"Content-Type":"application/json"});
        res.end(JSON.stringify({error:String(e.message||e)}));
      }
    });
    return;
  }
  if(url==="/" || url==="/index.html"){
    var fp=path.join(__dirname,"index.html");
    if(fs.existsSync(fp)){
      res.writeHead(200,{"Content-Type":"text/html; charset=utf-8"});
      res.end(fs.readFileSync(fp));
    } else { res.writeHead(404); res.end("index.html missing"); }
    return;
  }
  res.writeHead(404); res.end("not found");
});

server.listen(PORT,function(){ console.log("PORTFOLIO_PLATFORM_READY http://127.0.0.1:"+PORT); });