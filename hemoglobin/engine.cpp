// Software renderer for molecular cinema: exact sphere impostors + triangle meshes into a supersampled
// G-buffer, soft shadow map, SSAO, fresnel "ghost" layers, additive glows, depth of field, bloom.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
using std::vector; using std::min; using std::max;
typedef uint32_t u32;
struct V3{float x,y,z;};
static inline V3 operator+(V3 a,V3 b){return{a.x+b.x,a.y+b.y,a.z+b.z};}
static inline V3 operator-(V3 a,V3 b){return{a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V3 operator*(V3 a,float s){return{a.x*s,a.y*s,a.z*s};}
static inline V3 operator*(V3 a,V3 b){return{a.x*b.x,a.y*b.y,a.z*b.z};}
static inline float dot(V3 a,V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V3 cross(V3 a,V3 b){return{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static inline V3 norm(V3 a){float l=sqrtf(dot(a,a))+1e-20f;return a*(1/l);}
static inline float cl(float x,float a=0,float b=1){return x<a?a:(x>b?b:x);}
static inline V3 mix(V3 a,V3 b,float t){return a*(1-t)+b*t;}
struct Sph{V3 c;float r;V3 col;float em;};          // view space, albedo, emission
struct Model{vector<float> p,r,c;int n;float rad;};   // local xyz, radius, rgb
struct Mesh{vector<float> v,nn,c;vector<int> f;int nv,nf;};
static const float INF=1e9f; static const u32 NONE=0xffffffffu, TRI=0x80000000u;

struct Env{ // filled from python, all floats, order matters
  float fov; float key[3]; float keyc[3]; float amb_hi[3]; float amb_lo[3]; float rim[3]; float rimc[3];
  float fog[3]; float fog0,fog1; float bg_top[3]; float bg_bot[3]; float glowpos[2]; float glowc[3]; float glowr;
  float ao_r, ao_i; float sh_c[3]; float sh_r; float sh_on; float focus, aperture; float bloom, bloom_th; float expo;
  float spec, wrap, vign, outline, sat, grain; float nearz;
};
static int W,H,SS,SW,SH; static const int SMN=1536;
static vector<Model> models; static vector<Mesh> meshes; static vector<Sph> sph;
static vector<float> zb,sm,zmin1,aob; static vector<u32> idb; static vector<V3> tn,tc; static vector<float> tem;
static vector<V3> gacc; static vector<float> galpha,gtrans; // OIT accumulation
static vector<V3> hdr,add1; static Env E; static V3 vR,vU,vF,vP; static float F; // camera basis
static V3 lx,ly,lz; static V3 shc; // light basis in view space
struct Spr{V3 c;float r;V3 col;float soft;}; static vector<Spr> sprs;
static u32 seed=1;

extern "C"{
void init(int w,int h,int ss){W=w;H=h;SS=ss;SW=w*ss;SH=h*ss;zb.assign(SW*SH,INF);idb.assign(SW*SH,NONE);tn.resize(SW*SH);tc.resize(SW*SH);tem.resize(SW*SH);
  gacc.resize(SW*SH);galpha.resize(SW*SH);gtrans.resize(SW*SH);sm.resize(SMN*SMN);hdr.resize(W*H);add1.resize(W*H);zmin1.resize(W*H);aob.resize(W*H);}
int env_size(){return sizeof(Env)/4;}
int add_model(int n,const float*p,const float*r,const float*c,int id){Model m;m.n=n;m.p.assign(p,p+3*n);m.r.assign(r,r+n);m.c.assign(c,c+3*n);m.rad=0;
  for(int i=0;i<n;i++)m.rad=max(m.rad,sqrtf(p[3*i]*p[3*i]+p[3*i+1]*p[3*i+1]+p[3*i+2]*p[3*i+2])+r[i]);
  if(id>=0&&id<(int)models.size()){models[id]=std::move(m);return id;}models.push_back(std::move(m));return models.size()-1;}
int add_mesh(int nv,const float*v,const float*nn,const float*c,int nf,const int*f,int id){Mesh m;m.nv=nv;m.nf=nf;m.v.assign(v,v+3*nv);m.nn.assign(nn,nn+3*nv);m.c.assign(c,c+3*nv);m.f.assign(f,f+3*nf);
  if(id>=0&&id<(int)meshes.size()){meshes[id]=std::move(m);return id;}meshes.push_back(std::move(m));return meshes.size()-1;}
void begin(const float*pos,const float*rgt,const float*up,const float*fwd,const float*env){
  vP={pos[0],pos[1],pos[2]};vR={rgt[0],rgt[1],rgt[2]};vU={up[0],up[1],up[2]};vF={fwd[0],fwd[1],fwd[2]};memcpy(&E,env,sizeof(Env));
  F=0.5f*H/tanf(E.fov*0.5f);std::fill(zb.begin(),zb.end(),INF);std::fill(idb.begin(),idb.end(),NONE);std::fill(gacc.begin(),gacc.end(),V3{0,0,0});
  std::fill(galpha.begin(),galpha.end(),0.f);std::fill(gtrans.begin(),gtrans.end(),1.f);std::fill(add1.begin(),add1.end(),V3{0,0,0});
  sph.clear();sprs.clear();
  V3 k=norm(V3{E.key[0],E.key[1],E.key[2]});lz=V3{dot(k,vR),dot(k,vU),dot(k,vF)};V3 t=fabsf(lz.y)<.9f?V3{0,1,0}:V3{1,0,0};lx=norm(cross(t,lz));ly=cross(lz,lx);
  V3 d=V3{E.sh_c[0],E.sh_c[1],E.sh_c[2]}-vP;shc=V3{dot(d,vR),dot(d,vU),dot(d,vF)};std::fill(sm.begin(),sm.end(),-INF);}
}
static const int TS=32;static vector<float> tzm;static int tw,th;static long since=0;
static void retile(){tw=(SW+TS-1)/TS;th=(SH+TS-1)/TS;tzm.assign(tw*th,0);for(int ty=0;ty<th;ty++)for(int y=ty*TS;y<min(SH,(ty+1)*TS);y++){const float*z=&zb[y*SW];for(int tx=0;tx<tw;tx++){float m=0;int e=min(SW,(tx+1)*TS);for(int x=tx*TS;x<e;x++)m=max(m,z[x]);float&t=tzm[ty*tw+tx];if(m>t)t=m;}}since=0;}
static bool hidden(V3 c,float r){float zn=c.z-r;if(zn<E.nearz)return false;float f=F*SS,cx=SW*.5f+f*c.x/c.z,cy=SH*.5f-f*c.y/c.z,rr=f*r/zn*1.15f+2;int x0=max(0,(int)((cx-rr)/TS)),x1=min(tw-1,(int)((cx+rr)/TS)),y0=max(0,(int)((cy-rr)/TS)),y1=min(th-1,(int)((cy+rr)/TS));
  if((x1-x0+1)*(y1-y0+1)>400)return false;for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++)if(tzm[y*tw+x]>zn)return false;return true;}
static inline V3 toView(V3 p){V3 d=p-vP;return{dot(d,vR),dot(d,vU),dot(d,vF)};}
static inline V3 toViewD(V3 d){return{dot(d,vR),dot(d,vU),dot(d,vF)};}
static void rasterSphere(const Sph&s,u32 id){
  float zc=s.c.z; if(zc-s.r<E.nearz)return; float f=F*SS; float sl=1.f/sqrtf(max(zc*zc-s.r*s.r,1e-6f));
  float r2=f*s.r*sl; float ex=1+0.5f*(s.c.x*s.c.x+s.c.y*s.c.y)/(zc*zc); r2*=ex;
  float cx=SW*.5f+f*s.c.x/zc, cy=SH*.5f-f*s.c.y/zc; float ox=f*s.c.x/zc*(s.r*s.r)/(zc*zc),oy=-f*s.c.y/zc*(s.r*s.r)/(zc*zc);
  if(r2<0.75f){int x=(int)cx,y=(int)cy;if(x<0||y<0||x>=SW||y>=SH||cx<0||cy<0)return;int k=y*SW+x;if(zc<zb[k]){zb[k]=zc;idb[k]=id;}return;}
  int x0=max(0,(int)floorf(cx+ox-r2-1)),x1=min(SW-1,(int)ceilf(cx+ox+r2+1)),y0=max(0,(int)floorf(cy+oy-r2-1)),y1=min(SH-1,(int)ceilf(cy+oy+r2+1));
  if(x0>x1||y0>y1)return; float cc=dot(s.c,s.c)-s.r*s.r; float iv=1/f;
  for(int y=y0;y<=y1;y++){float dy=(SH*.5f-(y+.5f))*iv;float*z=&zb[y*SW];u32*idp=&idb[y*SW];float ay=1+dy*dy,by=dy*s.c.y+s.c.z;
    #pragma omp simd
    for(int x=x0;x<=x1;x++){float dx=((x+.5f)-SW*.5f)*iv;float a=ay+dx*dx,b=by+dx*s.c.x;float D=b*b-a*cc;float t=(b-sqrtf(max(D,0.f)))/a;bool h=(D>0)&(t<z[x]);z[x]=h?t:z[x];idp[x]=h?id:idp[x];}}}
static void shadowSphere(V3 c,float r){
  V3 d=c-shc;float u=dot(d,lx),v=dot(d,ly),w=dot(d,lz);float R=E.sh_r;if(fabsf(u)>R+r||fabsf(v)>R+r)return;float k=SMN/(2*R);float cx=(u+R)*k,cy=(v+R)*k,rr=max(r*k,.8f);
  int x0=max(0,(int)floorf(cx-rr)),x1=min(SMN-1,(int)ceilf(cx+rr)),y0=max(0,(int)floorf(cy-rr)),y1=min(SMN-1,(int)ceilf(cy+rr));float ik=1/k,rr2=rr*rr;
  for(int y=y0;y<=y1;y++){float*z=&sm[y*SMN];float dy=(y+.5f-cy);float dy2=dy*dy;
    #pragma omp simd
    for(int x=x0;x<=x1;x++){float dx=x+.5f-cx;float q=rr2-dx*dx-dy2;float t=w+sqrtf(max(q,0.f))*ik;z[x]=(q>0&&t>z[x])?t:z[x];}}}
extern "C"{
// inst: per instance 12 floats rotation(3x3 row-major, may include scale) + translation; scale; tint rgb, tint mix; emission; mult; keep
void draw(int id,int n,const float*ins,int stride,int cast){
  const Model&m=models[id];float tx=.5f*W/F,ty=.5f*H/F;float nx=1/sqrtf(1+tx*tx),ny=1/sqrtf(1+ty*ty);
  static vector<std::pair<float,int>> ord;ord.resize(n);for(int i=0;i<n;i++){const float*q=ins+i*stride;ord[i]={toView(V3{q[9],q[10],q[11]}).z,i};}std::sort(ord.begin(),ord.end());retile();
  for(int oi=0;oi<n;oi++){int i=ord[oi].second;const float*q=ins+i*stride;float sc=q[12];if(since>60000)retile();V3 tint={q[13],q[14],q[15]};float mx=q[16],em=q[17],mul=q[18],keep=q[19];
    V3 T=toView(V3{q[9],q[10],q[11]});float R=m.rad*sc;bool vis=T.z+R>E.nearz&&(fabsf(T.x)-tx*T.z)*nx<R&&(fabsf(T.y)-ty*T.z)*ny<R&&T.z-R<E.fog1*1.6f;
    bool shd=cast&&E.sh_on>0;if(shd){V3 d=T-shc;shd=fabsf(dot(d,lx))<E.sh_r+R&&fabsf(dot(d,ly))<E.sh_r+R;}
    if(vis&&hidden(T,R))vis=false;
    if(!vis&&!shd)continue; since+=vis?m.n:0;bool big=F*SS*.2f*sc/max(T.z-R,E.nearz)>5;
    V3 a=toViewD(V3{q[0],q[3],q[6]})*sc,b=toViewD(V3{q[1],q[4],q[7]})*sc,c=toViewD(V3{q[2],q[5],q[8]})*sc;
    for(int j=0;j<m.n;j++){ if(keep<1){u32 h=(u32)j*2654435761u;h^=h>>15;h*=2246822519u;h^=h>>13;if((h&0xffff)/65535.f>keep)continue;}
      const float*p=&m.p[3*j];float r=m.r[j]*sc;V3 v=T+a*p[0]+b*p[1]+c*p[2];
      if(shd)shadowSphere(v,r);
      if(!vis)continue; if(v.z-r<E.nearz||fabsf(v.x)-tx*v.z>r*1.8f||fabsf(v.y)-ty*v.z>r*1.8f)continue;
      if(big&&hidden(v,r))continue;const float*k=&m.c[3*j];V3 col=mix(V3{k[0],k[1],k[2]},tint,mx)*mul;sph.push_back({v,r,col,em});rasterSphere(sph.back(),(u32)sph.size()-1);}}}
void sprites(int n,const float*d){for(int i=0;i<n;i++,d+=8){V3 c=toView(V3{d[0],d[1],d[2]});if(c.z>E.nearz)sprs.push_back({c,d[3],V3{d[4],d[5],d[6]},d[7]});}}
// ghost<0: opaque. ghost>=0: alpha at facing; edge = alpha at grazing; power
void draw_mesh(int id,const float*q,float ghost,float edge,float pw,float em,float bump,float bfreq,int cast){
  const Mesh&m=meshes[id];bool closed=cast!=0||bump<.03f;float wind=0;static vector<V3> vv,nv;vv.resize(m.nv);nv.resize(m.nv);V3 T=toView(V3{q[9],q[10],q[11]});float sc=q[12];V3 tint={q[13],q[14],q[15]};float mx=q[16],mul=q[18];
  V3 a=toViewD(V3{q[0],q[3],q[6]}),b=toViewD(V3{q[1],q[4],q[7]}),c=toViewD(V3{q[2],q[5],q[8]});
  for(int i=0;i<m.nv;i++){const float*p=&m.v[3*i];const float*n=&m.nn[3*i];vv[i]=T+(a*p[0]+b*p[1]+c*p[2])*sc;nv[i]=a*n[0]+b*n[1]+c*n[2];}
  float f=F*SS;bool op=ghost<0;
  // whole-mesh culling: frustum, then the occlusion tiles
  V3 mn={INF,INF,INF},mx2={-INF,-INF,-INF};for(auto&v:vv){mn={min(mn.x,v.x),min(mn.y,v.y),min(mn.z,v.z)};mx2={max(mx2.x,v.x),max(mx2.y,v.y),max(mx2.z,v.z)};}V3 cen=(mn+mx2)*.5f;float rad=sqrtf(dot(mx2-mn,mx2-mn))*.5f;
  float tx_=.5f*W/F,ty_=.5f*H/F;bool vis=cen.z+rad>E.nearz&&(fabsf(cen.x)-tx_*cen.z)/sqrtf(1+tx_*tx_)<rad&&(fabsf(cen.y)-ty_*cen.z)/sqrtf(1+ty_*ty_)<rad;
  if(vis){retile();if(hidden(cen,rad))vis=false;}
  bool scast=op&&cast&&E.sh_on>0;if(scast){V3 d=cen-shc;scast=fabsf(dot(d,lx))<E.sh_r+rad&&fabsf(dot(d,ly))<E.sh_r+rad;}if(!vis&&!scast)return;
  if(op&&closed){double sv=0;for(int t=0;t<m.nf;t++){V3 a0=vv[m.f[3*t]]-cen,b0=vv[m.f[3*t+1]]-cen,c0=vv[m.f[3*t+2]]-cen;sv+=dot(a0,cross(b0,c0));}wind=sv>0?1.f:-1.f;} // signed volume -> outward side
  for(int t=0;t<m.nf;t++){int i0=m.f[3*t],i1=m.f[3*t+1],i2=m.f[3*t+2];V3 A=vv[i0],B=vv[i1],C=vv[i2];
    if(scast){V3 g=(A+B+C)*(1/3.f);float r=sqrtf(max(dot(A-g,A-g),dot(B-g,B-g)));shadowSphere(g-lz*r*.6f,r);}
    if(!vis||A.z<E.nearz||B.z<E.nearz||C.z<E.nearz)continue;
    if(op&&closed){V3 g=cross(B-A,C-A);if(dot(g,A)*wind>0)continue;}
    float ax=SW*.5f+f*A.x/A.z,ay=SH*.5f-f*A.y/A.z,bx=SW*.5f+f*B.x/B.z,by=SH*.5f-f*B.y/B.z,cx=SW*.5f+f*C.x/C.z,cy=SH*.5f-f*C.y/C.z;
    int x0=max(0,(int)floorf(min(ax,min(bx,cx)))),x1=min(SW-1,(int)ceilf(max(ax,max(bx,cx)))),y0=max(0,(int)floorf(min(ay,min(by,cy)))),y1=min(SH-1,(int)ceilf(max(ay,max(by,cy))));
    if(x0>x1||y0>y1)continue;float ar=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax);if(fabsf(ar)<1e-6f)continue;float ia=1/ar;float iz0=1/A.z,iz1=1/B.z,iz2=1/C.z;
    const float*k0=&m.c[3*i0],*k1=&m.c[3*i1],*k2=&m.c[3*i2];const float*p0=&m.v[3*i0],*p1=&m.v[3*i1],*p2=&m.v[3*i2];
    for(int y=y0;y<=y1;y++){float py=y+.5f;for(int x=x0;x<=x1;x++){float px=x+.5f;
      float w1=((px-ax)*(cy-ay)-(py-ay)*(cx-ax))*ia,w2=((bx-ax)*(py-ay)-(by-ay)*(px-ax))*ia,w0=1-w1-w2;if(w0<0||w1<0||w2<0)continue;
      float iz=w0*iz0+w1*iz1+w2*iz2,z=1/iz;int k=y*SW+x;if(z>=zb[k])continue;float u0=w0*iz0*z,u1=w1*iz1*z,u2=w2*iz2*z;
      V3 N=norm(nv[i0]*u0+nv[i1]*u1+nv[i2]*u2);V3 V=norm(V3{(px-SW*.5f)/f,(SH*.5f-py)/f,1});if(dot(N,V)>0){N=N*-1;}
      V3 col=mix(V3{k0[0]*u0+k1[0]*u1+k2[0]*u2,k0[1]*u0+k1[1]*u1+k2[1]*u2,k0[2]*u0+k1[2]*u1+k2[2]*u2},tint,mx)*mul;
      if(bump>0){V3 O={p0[0]*u0+p1[0]*u1+p2[0]*u2,p0[1]*u0+p1[1]*u1+p2[1]*u2,p0[2]*u0+p1[2]*u1+p2[2]*u2};O=O*bfreq;
        V3 g={0,0,0};float am=1;for(int o=0;o<3;o++){V3 q2=O*(float)(1<<o);g.x+=am*(sinf(q2.x*1.7f+2.1f*sinf(q2.y*1.3f+o)+q2.z)*cosf(q2.z*1.1f+q2.y*.7f));g.y+=am*(sinf(q2.y*1.9f+1.7f*sinf(q2.z*1.2f+o)+q2.x)*cosf(q2.x*1.3f-q2.z*.6f));g.z+=am*(sinf(q2.z*1.6f+1.9f*sinf(q2.x*1.4f+o)+q2.y)*cosf(q2.y*.9f+q2.x*.8f));am*=.6f;}
        N=norm(N+g*bump);if(dot(N,V)>0)N=N-V*dot(N,V);}
      if(op){zb[k]=z;idb[k]=TRI;tn[k]=N;tc[k]=col;tem[k]=em;}
      else{float fr=powf(cl(1-fabsf(dot(N,V))),pw);float al=min(ghost+(edge-ghost)*fr,.985f);float fg=cl((z-E.fog0)/(E.fog1-E.fog0));al*=1-fg*fg;
        float nl=max(0.f,dot(N,lz));V3 h=norm(lz-V);float sp=powf(max(0.f,dot(N,h)),60)*E.spec*2.f;V3 cc=col*(.45f+.55f*nl+em)+V3{sp,sp,sp}*(al>0?1.f:0.f);
        float w=al*(1.f/(1e-3f+z*iz*1.f))*powf(1.f/(1+z/E.fog1),3);gacc[k]=gacc[k]+cc*w;galpha[k]+=w;gtrans[k]*=1-al;}
    }}}}
static inline float hsh(int x,int y){float f=52.9829189f*fmodf(0.06711056f*x+0.00583715f*y,1.f);return f-floorf(f);}
void finish(uint8_t*out,float*zout){
  // --- 1x min depth for AO / sprites / DOF
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){float z=INF;for(int j=0;j<SS;j++)for(int i=0;i<SS;i++)z=min(z,zb[(y*SS+j)*SW+x*SS+i]);zmin1[y*W+x]=z;}
  // --- AO at half res, two radii
  int aw=W/2,ah=H/2;static vector<float> a0,az;a0.assign(aw*ah,1);az.assign(aw*ah,INF);
  for(int y=0;y<ah;y++)for(int x=0;x<aw;x++)az[y*aw+x]=zmin1[(y*2)*W+x*2];
  static float sx[16],sy[16],srr[16];static bool ini=false;if(!ini){ini=true;for(int i=0;i<16;i++){float r=sqrtf((i+.5f)/16),t=i*2.39996f;sx[i]=r*cosf(t);sy[i]=r*sinf(t);srr[i]=r;}}
  float hf=F*.5f;
  if(E.ao_i>0)for(int y=0;y<ah;y++)for(int x=0;x<aw;x++){float z=az[y*aw+x];if(z>E.fog1*1.5f)continue;float rot=hsh(x&3,y&3)*6.2831853f+((x&3)*4+(y&3))*.3927f;float cs=cosf(rot),sn=sinf(rot);
    int xl=max(x-1,0),xr=min(x+1,aw-1),yl=max(y-1,0),yr=min(y+1,ah-1);float zl=az[y*aw+xl],zr=az[y*aw+xr],zu=az[yl*aw+x],zd=az[yr*aw+x];
    float dzx=fabsf(zr-z)<fabsf(z-zl)?zr-z:z-zl,dzy=fabsf(zd-z)<fabsf(z-zu)?zd-z:z-zu;float mxs=6*z/hf;dzx=cl(dzx,-mxs,mxs);dzy=cl(dzy,-mxs,mxs);
    float occ=0;for(int s=0;s<2;s++){float rw=E.ao_r*(s?1.f:.28f);float rp=min(rw*hf/z,ah*.22f);if(rp<1.2f)continue;float o=0;
      for(int i=0;i<16;i+=1){float ox=(sx[i]*cs-sy[i]*sn)*rp,oy=(sx[i]*sn+sy[i]*cs)*rp;int X=x+(int)lrintf(ox),Y=y+(int)lrintf(oy);if(X<0||Y<0||X>=aw||Y>=ah)continue;
        float zz=az[Y*aw+X];float pl=z+dzx*ox+dzy*oy*1.f;pl=z+(pl-z)*.6f;float d=(pl-zz)/rw;if(d>0.04f){float fall=d>1.f?1.f/(d*d*d):1;o+=min(d*2.2f,1.f)*fall;}}
      occ+=o/16*(s?1.f:.8f);}
    a0[y*aw+x]=expf(-E.ao_i*1.5f*occ);}
  {static vector<float> b;b.resize(aw*ah);for(int p=0;p<2;p++){for(int y=0;y<ah;y++)for(int x=0;x<aw;x++){float z=az[y*aw+x],s=0,w=0;for(int i=-2;i<=2;i++){int X=p?x:x+i,Y=p?y+i:y;if(X<0||Y<0||X>=aw||Y>=ah)continue;float ww=1.f/(1+fabsf(az[Y*aw+X]-z)*8/E.ao_r);s+=ww*a0[Y*aw+X];w+=ww;}b[y*aw+x]=s/w;}a0.swap(b);}}
  // --- shade
  V3 KC={E.keyc[0],E.keyc[1],E.keyc[2]},AH={E.amb_hi[0],E.amb_hi[1],E.amb_hi[2]},AL={E.amb_lo[0],E.amb_lo[1],E.amb_lo[2]},RC={E.rimc[0],E.rimc[1],E.rimc[2]},FC={E.fog[0],E.fog[1],E.fog[2]};
  V3 rimd=norm(toViewD(V3{E.rim[0],E.rim[1],E.rim[2]})),upv=toViewD(V3{0,1,0});float iv=1.f/(F*SS);float R=E.sh_r,kk=SMN/(2*R),bias=E.sh_r*.006f;float iss=1.f/(SS*SS);
  float asp=(float)W/H;
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){V3 sum={0,0,0};float wsum=0;
    float uu=(float)x/W,vv=(float)y/H;V3 bg=mix(V3{E.bg_top[0],E.bg_top[1],E.bg_top[2]},V3{E.bg_bot[0],E.bg_bot[1],E.bg_bot[2]},vv);
    {float dx=(uu-E.glowpos[0])*asp,dy=vv-E.glowpos[1];float g=expf(-(dx*dx+dy*dy)/(E.glowr*E.glowr));bg=bg+V3{E.glowc[0],E.glowc[1],E.glowc[2]}*g;}
    float aoc[4],azc[4];int hx=min(x>>1,aw-1),hy=min(y>>1,ah-1),hx2=min(hx+(x&1),aw-1),hy2=min(hy+(y&1),ah-1);aoc[0]=a0[hy*aw+hx];aoc[1]=a0[hy*aw+hx2];aoc[2]=a0[hy2*aw+hx];aoc[3]=a0[hy2*aw+hx2];azc[0]=az[hy*aw+hx];azc[1]=az[hy*aw+hx2];azc[2]=az[hy2*aw+hx];azc[3]=az[hy2*aw+hx2];
    for(int j=0;j<SS;j++)for(int i=0;i<SS;i++){int k=(y*SS+j)*SW+x*SS+i;u32 id=idb[k];V3 col=bg;
      if(id!=NONE){float z=zb[k];V3 P={((x*SS+i+.5f)-SW*.5f)*iv*z,(SH*.5f-(y*SS+j+.5f))*iv*z,z};V3 N,al;float em;
        if(id==TRI){N=tn[k];al=tc[k];em=tem[k];}else{const Sph&s=sph[id];N=norm(P-s.c);al=s.col;em=s.em;}
        float ws=0,ao=0;for(int q=0;q<4;q++){float ww=1.f/(1e-3f+fabsf(azc[q]-z)/E.ao_r);ws+=ww;ao+=ww*aoc[q];}ao/=ws;
        V3 V=norm(P);float nl=dot(N,lz);float sh=1;
        if(E.sh_on>0&&nl>-E.wrap){V3 d=P+N*bias-shc;float u=(dot(d,lx)+R)*kk,v=(dot(d,ly)+R)*kk,w=dot(d,lz);if(u>8&&v>8&&u<SMN-9&&v<SMN-9){float rt=(hsh(x,y)+(j*SS+i)*.25f)*6.2831853f;float c=cosf(rt),s=sinf(rt);float lit=0;
            for(int q=0;q<5;q++){float a=sx[q*3+1]*7.f,b=sy[q*3+1]*7.f;int X=(int)(u+a*c-b*s),Y=(int)(v+a*s+b*c);float dd=sm[Y*SMN+X]-w-bias;lit+=dd<=0?1:cl(1-dd/(bias*2.5f));}
            float ed=max(fabsf(u/SMN*2-1),fabsf(v/SMN*2-1));sh=lit/5;sh+= (1-sh)*cl((ed-.85f)/.13f);}}
        sh=1-E.sh_on*(1-sh);
        float df=max(0.f,(nl+E.wrap)/(1+E.wrap));df*=sh;float hm=.5f+.5f*dot(N,upv);
        V3 aoc3={powf(ao,1.f-.45f*al.x),powf(ao,1.f-.45f*al.y),powf(ao,1.f-.45f*al.z)};
        V3 c=al*(KC*df*(.45f+.55f*ao)+mix(AL,AH,hm)*aoc3);
        float nv=max(0.f,-dot(N,V));float fr=powf(cl(1-nv),3.2f);float rl=max(0.f,dot(N,rimd)*.6f+.4f);c=c+RC*(fr*rl*(.25f+.75f*ao));
        V3 h=norm(lz-V);float nh=max(0.f,dot(N,h));float sp=E.spec*(powf(nh,40)*.8f+powf(nh,9)*.10f)*sh*max(0.f,nl)*ao;c=c+KC*sp;
        c=c+al*em; float fg=cl((z-E.fog0)/(E.fog1-E.fog0));fg=1-(1-fg)*(1-fg);if(em>0)fg*=1/(1+em*.3f);c=mix(c,mix(FC,bg,cl(fg*1.2f-.2f)),fg);col=c;}
      if(galpha[k]>1e-30f){float a=1-gtrans[k];V3 gc=gacc[k]*(1/galpha[k]);col=col*gtrans[k]+gc*a;}
      float w=1/(1+max(col.x,max(col.y,col.z))*.7f);sum=sum+col*w;wsum+=w;}
    hdr[y*W+x]=sum*(1/wsum);}
  // --- outlines from depth discontinuities
  if(E.outline>0){for(int y=2;y<H-2;y++)for(int x=2;x<W-2;x++){float z=zmin1[y*W+x];if(z>E.fog1)continue;float d=0;const int o[4]={-2,2,-2*W,2*W};for(int q=0;q<4;q++)d=max(d,z-zmin1[y*W+x+o[q]]);float e=cl(d/(E.ao_r*1.2f)-.15f)*E.outline*(1-cl((z-E.fog0)/(E.fog1-E.fog0)));if(e>0)hdr[y*W+x]=hdr[y*W+x]*(1-e);}}
  // --- glow sprites (soft depth test)
  for(auto&s:sprs){float px=W*.5f+F*s.c.x/s.c.z,py=H*.5f-F*s.c.y/s.c.z,r=max(F*s.r/s.c.z,.9f);float foc=E.aperture>0?min(E.aperture*fabsf(1/s.c.z-1/E.focus)*F,40.f):0;float I=1;if(foc>r*.5f){float r2=sqrtf(r*r+foc*foc);I=(r*r)/(r2*r2);r=r2;}
    float fg=cl((s.c.z-E.fog0)/(E.fog1-E.fog0));I*=(1-fg)*(1-fg);if(I<.002f)continue;int x0=max(0,(int)(px-r)),x1=min(W-1,(int)(px+r+1)),y0=max(0,(int)(py-r)),y1=min(H-1,(int)(py+r+1));float ir=1/(r*r);float iw=1/(s.r*.8f+1e-6f);
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){float dx=x+.5f-px,dy=y+.5f-py;float q=1-(dx*dx+dy*dy)*ir;if(q<=0)continue;float dz=cl((zmin1[y*W+x]-s.c.z)*iw+.6f);if(dz<=0)continue;float a=s.soft>0?powf(q,1+s.soft):min(1.f,q*3);add1[y*W+x]=add1[y*W+x]+s.col*(a*I*dz);}}
  // --- depth of field
  if(E.aperture>0){static vector<V3> o;o.resize(W*H);static vector<float> coc,cm;coc.resize(W*H);cm.resize(W*H);const float MX=18;
    for(int i=0;i<W*H;i++){float z=min(zmin1[i],E.fog1*1.5f);float c=E.aperture*F*(1/E.focus-1/z);coc[i]=cl(c,-MX,MX);}
    // near-field spread: tile max of |coc|
    int TW=(W+15)/16,TH=(H+15)/16;static vector<float> tm,tm2;tm.assign(TW*TH,0);for(int y=0;y<H;y++)for(int x=0;x<W;x++){float a=fabsf(coc[y*W+x]);float&t=tm[(y/16)*TW+x/16];if(a>t)t=a;}
    tm2=tm;for(int y=0;y<TH;y++)for(int x=0;x<TW;x++){float m=tm[y*TW+x];for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){int X=x+i,Y=y+j;if(X<0||Y<0||X>=TW||Y>=TH)continue;m=max(m,tm[Y*TW+X]);}tm2[y*TW+x]=m;}
    const int NS=36;static float dx[NS],dy[NS],dr[NS];for(int i=0;i<NS;i++){dr[i]=sqrtf((i+.5f)/NS);dx[i]=dr[i]*cosf(i*2.39996f);dy[i]=dr[i]*sinf(i*2.39996f);}
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){int k=y*W+x;float m=tm2[(y/16)*TW+x/16];if(m<.7f){o[k]=hdr[k];continue;}float c0=fabsf(coc[k]);float z0=zmin1[k];float ra=hsh(x,y)*6.2831853f,rc=cosf(ra),rs=sinf(ra);V3 s=hdr[k];float w=1;s=s*(1/(1+c0*c0*.06f));w=1/(1+c0*c0*.06f);
      for(int i=0;i<NS;i++){int X=x+(int)lrintf((dx[i]*rc-dy[i]*rs)*m),Y=y+(int)lrintf((dx[i]*rs+dy[i]*rc)*m);if(X<0||Y<0||X>=W||Y>=H)continue;int q=Y*W+X;float d=dr[i]*m;float c=fabsf(coc[q]);if(zmin1[q]>z0)c=min(c,c0*1.0f+.0f);float a=cl(c-d+.8f);if(a<=0)continue;float ww=a/(1+c*c*.06f);s=s+hdr[q]*ww;w+=ww;}
      o[k]=s*(1/w);}
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){int k=y*W+x;float m=tm2[(y/16)*TW+x/16];if(m<1.5f||x<2||y<2||x>=W-2||y>=H-2){hdr[k]=o[k];continue;}float t=cl((max(fabsf(coc[k]),min(m*.0f,1.f))-1.f)*.5f);V3 a={0,0,0};float w=0;for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){int q=k+j*W+i;float ww=fabsf(coc[q])>1.f?1.f:.02f;a=a+o[q]*ww;w+=ww;}hdr[k]=mix(o[k],a*(1/w),t);}}
  for(int i=0;i<W*H;i++)hdr[i]=hdr[i]+add1[i];
  // --- bloom: 3-level pyramid
  if(E.bloom>0){static vector<V3> L[5],t;int w=W,h=H;vector<V3>*src=&hdr;int ws2[5],hs2[5];
    for(int l=0;l<5;l++){int nw=w/2,nh=h/2;L[l].resize(nw*nh);for(int y=0;y<nh;y++)for(int x=0;x<nw;x++){V3 s=((*src)[(2*y)*w+2*x]+(*src)[(2*y)*w+2*x+1]+(*src)[(2*y+1)*w+2*x]+(*src)[(2*y+1)*w+2*x+1])*.25f;
        if(l==0){float m=max(s.x,max(s.y,s.z));float k=max(0.f,m-E.bloom_th)/(m+1e-4f);s=s*k;float cap=m*k>6?6/(m*k):1;s=s*cap;}L[l][y*nw+x]=s;}
      t.resize(nw*nh);static const float g[5]={.06136f,.24477f,.38774f,.24477f,.06136f};for(int p=0;p<2;p++){for(int y=0;y<nh;y++)for(int x=0;x<nw;x++){V3 s={0,0,0};for(int i=-2;i<=2;i++){int X=p?x:min(max(x+i,0),nw-1),Y=p?min(max(y+i,0),nh-1):y;s=s+L[l][Y*nw+X]*g[i+2];}t[y*nw+x]=s;}L[l].swap(t);}
      w=nw;h=nh;ws2[l]=w;hs2[l]=h;src=&L[l];}
    for(int l=3;l>=0;l--){int w0=ws2[l],h0=hs2[l],w1=ws2[l+1],h1=hs2[l+1];for(int y=0;y<h0;y++)for(int x=0;x<w0;x++){float fx=cl((x+.5f)*.5f-.5f,0,w1-1.001f),fy=cl((y+.5f)*.5f-.5f,0,h1-1.001f);int X=fx,Y=fy;fx-=X;fy-=Y;const V3*q=&L[l+1][Y*w1+X];L[l][y*w0+x]=L[l][y*w0+x]+mix(mix(q[0],q[1],fx),mix(q[w1],q[w1+1],fx),fy);}}
    int w1=ws2[0],h1=hs2[0];for(int y=0;y<H;y++)for(int x=0;x<W;x++){float fx=cl((x+.5f)*.5f-.5f,0,w1-1.001f),fy=cl((y+.5f)*.5f-.5f,0,h1-1.001f);int X=fx,Y=fy;fx-=X;fy-=Y;const V3*q=&L[0][Y*w1+X];hdr[y*W+x]=hdr[y*W+x]+mix(mix(q[0],q[1],fx),mix(q[w1],q[w1+1],fx),fy)*(E.bloom*.35f);}}
  // --- tone map (ACES-ish), vignette, dither
  seed=seed*1664525u+1013904223u;u32 rs=seed|1;
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){V3 c=hdr[y*W+x]*E.expo;float dx=((float)x/W-.5f)*1.1f,dy=(float)y/H-.5f;float vg=1-E.vign*cl((dx*dx+dy*dy)*2.2f-.12f);c=c*vg;float L=c.x*.2126f+c.y*.7152f+c.z*.0722f;c=mix(V3{L,L,L},c,E.sat);c={max(c.x,0.f),max(c.y,0.f),max(c.z,0.f)};{float m=max(c.x,max(c.y,c.z));float t=m/(m+1.6f)*.42f;c=mix(c,V3{m*.92f,m*.86f,m*.84f},t*t*1.6f);}
    auto T=[](float v){v*=.72f;return cl((v*(2.51f*v+.03f))/(v*(2.43f*v+.59f)+.14f));};
    float o[3]={T(c.x),T(c.y),T(c.z)};rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;float n=((rs&0xffff)/65535.f-.5f);
    for(int q=0;q<3;q++){float v=powf(o[q],1/2.2f)*255+n*(1.f+E.grain)+.5f;out[(y*W+x)*4+q]=(uint8_t)cl(v,0,255);}out[(y*W+x)*4+3]=255;}
  if(zout)memcpy(zout,zmin1.data(),W*H*4);
}
int nsph(){return sph.size();}
}
