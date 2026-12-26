"""
catbond_mc.py - Monte Carlo pricing of catastrophe bonds and trading regions.

Independent re-implementation of the structural model in
  Cho, Po-Cheng (2026), "Market Distribution and Trading Willingness in the
  Catastrophe Bond Market", Master's thesis, NYCU (advisor: Tian-Shyr Dai).

Four contracts: {indemnity, industry index} x {per occurrence, annual aggregate},
partial injection, issued through an SPV.  Amounts are in USD million.

Requires numpy, scipy and a C compiler (gcc or clang).   Run:  python catbond_mc.py
"""
import ctypes, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from math import exp
import numpy as np
from scipy.optimize import brentq

C_CODE = r"""
#include <math.h>
#include <stdint.h>
typedef struct { uint64_t s[4]; } rng;                       /* xoshiro256** */
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(rng*g){uint64_t*s=g->s,r=rotl(s[1]*5,7)*9,t=s[1]<<17;
  s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return r;}
static inline double u01(rng*g){return ((nx(g)>>11)+0.5)*(1.0/9007199254740992.0);}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);
  z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void seed(rng*g,uint64_t s){for(int i=0;i<4;i++)g->s[i]=sm(&s);}

/* p : V0 D tau coupon sigma T r lambda h par gamma spread E[X|event] basis_prop
   ip: n/yr 3L 3Ld f indemnity aggregate bond_on JN barrier_mode                 */

/* One period's catastrophe: K = industry loss, X = insurer loss, both in rungs. */
static inline void draw(rng*g,double q,const double*cdf,int JN,double bp,int*X,int*K){
  *X=*K=0;
  if(u01(g)<q){
    double v=u01(g); int lo=0,hi=JN-1;
    while(lo<hi){int m=(lo+hi)/2; if(cdf[m]>=v)hi=m; else lo=m+1;}
    int k3=3*(lo+1), e=(int)(u01(g)*3)-1;                    /* e = -1, 0, +1     */
    *K=k3; *X = bp>0 ? k3+e*(int)lround(k3*bp*2.0/3.0) : k3+2*e;
  }}

/* Rungs newly paid this period, given the contract and the remaining layer.     */
static inline int payout(int X,int K,int t,int n,int A3,int f,int ind,int ann,
                         int*acc,int*paid,int rem){
  int x=ind?X:K,pay=0;
  if(ann){ if(t%n==0){*acc=0;*paid=0;}                        /* new risk year    */
           if(x>f){*acc+=x; pay=*acc-A3-*paid;} }             /* franchise test   */
  else if(x) pay=x-A3;
  if(pay>rem)pay=rem; if(pay<0)pay=0; *paid+=pay; return pay; }

/* out[nb][8]: equity, debt, investor(insurer part), investor(SPV part),
               tax shield, bankruptcy cost, capital shortfall, default prob.      */
void sim(const double*p,const int*ip,const double*cdf,long npb,int nb,uint64_t sd,double*out){
  double V0=p[0],D=p[1],tau=p[2],cr=p[3],sig=p[4],T=p[5],r=p[6],lam=p[7],h=p[8],
         par=p[9],gam=p[10],sp=p[11],Ex=p[12],bp=p[13];
  int n=ip[0],A3=ip[1],W=ip[2]-ip[1],f=ip[3],ind=ip[4],ann=ip[5],on=ip[6],JN=ip[7],bm=ip[8];
  int N=(int)lround(T*n);
  double dt=1.0/n,q=1-exp(-lam*dt),g=exp(r*dt),comp=q*Ex*h,cd=D*cr*dt,unit=on?par/W:0;
  double a=exp(-.5*sig*sig*dt),sq=sig*sqrt(dt),bx=bm?1.0:dt,df[512],bD[512],bA[512];
  for(int t=0;t<=N;t++){ double s=0; df[t]=exp(-r*t*dt);
    for(int j=1;j<=N-t;j++)s+=pow(1+r,-j*bx);
    bA[t]=s; bD[t]=D*pow(1+r,-(N-t)*bx)+(1-tau)*cd*(s+1); }    /* eq. 3.5-3.8      */
  for(int b=0;b<nb;b++){
    rng gl,gz; seed(&gl,sd*1000003ULL+2*b); seed(&gz,sd*1000003ULL+2*b+1);
    double S[8]={0};
    for(long i=0;i<npb/2;i++){
      int X[512],K[512]; double Z[512];
      for(int t=0;t<N;t++)draw(&gl,q,cdf,JN,bp,&X[t],&K[t]);
      for(int t=0;t<N;t+=2){double R=sqrt(-2*log(u01(&gz))),th=6.283185307179586*u01(&gz);
        Z[t]=R*cos(th);Z[t+1]=R*sin(th);}
      for(int sg=-1;sg<=1;sg+=2){                              /* antithetic pair  */
        double V=V0; int rem=W,acc=0,paid=0;
        for(int t=0;t<N;t++){
          V=(V*g+comp)*a*exp(sg*sq*Z[t])-X[t]*h;               /* eq. 3.2 and 3.4  */
          if(on){int pay=payout(X[t],K[t],t,n,A3,f,ind,ann,&acc,&paid,rem);
                 rem-=pay; V+=pay*unit;}
          double P=rem*unit*on, ci=P*sp*dt, cs=P*(g-1), d=df[t+1];
          double DB=bD[t+1]+(1-tau)*ci*(bA[t+1]+1);
          if(V<=DB){ S[1]+=d*(V>0?(1-gam)*V:0); S[5]+=d*(V>0?gam*V:0);
                     S[6]+=d*(V<0?-V:0); S[3]+=d*(P+cs); S[7]+=1; break; }
          S[4]+=d*tau*(cd+ci); S[1]+=d*cd; S[2]+=d*ci; S[3]+=d*cs; V-=(1-tau)*(cd+ci);
          if(t==N-1){S[0]+=d*(V-D); S[1]+=d*D; S[3]+=d*P;}
        }}}
    for(int j=0;j<8;j++)out[b*8+j]=S[j]/npb;
  }}

/* One-year loss development L_y = CF_y + e^-r ENL_{y+1} - ENL_y  (sec. 3.5.1)   */
void ly(const double*p,const int*ip,const double*cdf,long np,uint64_t sd,
        const double*G,const double*gross,float*out){
  double r=p[6],h=p[8],par=p[9],bp=p[13]; int n=ip[0],A3=ip[1],W=ip[2]-ip[1],f=ip[3],
    ind=ip[4],ann=ip[5],on=ip[6],JN=ip[7],Y=(int)lround(p[5]);
  double q=1-exp(-p[7]/n),unit=on?par/W:0; rng g; seed(&g,sd);
  for(long i=0;i<np;i++){ int rem=W,acc=0,paid=0;
    for(int y=0;y<Y;y++){ int r0=rem; double cf=0;
      for(int t=0;t<n;t++){ int X,K; draw(&g,q,cdf,JN,bp,&X,&K); double d=exp(-r*(t+1)/n);
        cf+=d*X*h; if(on){int pay=payout(X,K,t,n,A3,f,ind,ann,&acc,&paid,rem); rem-=pay; cf-=d*pay*unit;}}
      double e1=gross[y+1]-(on?G[(y+1)*(W+1)+rem]:0), e0=gross[y]-(on?G[y*(W+1)+r0]:0);
      out[(long)y*np+i]=(float)(cf+exp(-r)*e1-e0); }}}
"""
_dir = tempfile.mkdtemp()
with open(os.path.join(_dir, "engine.c"), "w") as fh:
    fh.write(C_CODE)
_so = os.path.join(_dir, "engine.so")
subprocess.run([os.environ.get("CC", "cc"), "-O3", "-ffast-math", "-shared", "-fPIC",
                os.path.join(_dir, "engine.c"), "-o", _so, "-lm"], check=True)
_lib = ctypes.CDLL(_so)
_d = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
_i = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

DESIGNS = [("Indemnity / occurrence", 1, 0), ("Index / occurrence", 0, 0),
           ("Indemnity / aggregate", 1, 1), ("Index / aggregate", 0, 1)]


class Tranche:
    """Firm, bond and catastrophe parameters.  L, Ld in loss units (1 unit = 3 rungs of h)."""
    def __init__(self, **k):
        self.__dict__.update(dict(n=12, JN=400, gamma=.4, sigma=.05, cr=.0625, tau=.271,
                                  c=.06, basis=0., barrier=0), **k)
        kk = np.arange(1, self.JN + 1)
        self.pk = kk ** (-float(self.s)); self.pk /= self.pk.sum()   # Zeta(s) truncated at JN
        self.cdf = np.cumsum(self.pk); self.cdf[-1] = 1.
        self.Ex = 3 * (self.pk * kk).sum()                           # mean rungs per event

    def _p(self, sp):
        return np.array([self.V, self.D, self.tau, self.cr, self.sigma, self.T, self.r, self.lam,
                         self.h, self.par, self.gamma, sp, self.Ex, self.basis], float)

    def _ip(self, ind, ann, on):
        return np.array([self.n, 3*(self.LA if ann else self.L), 3*(self.LdA if ann else self.Ld),
                         self.f if ann else 0, ind, ann, on, self.JN, self.barrier], np.int32)

    def values(self, ind, ann, on, spread, M=2_000_000, nb=40, seed=1):
        """Present value of every claim; one row per batch (nb batches of M/nb paths).
        The same seed gives the same catastrophes and Brownian paths for every contract."""
        p, ip = self._p(spread), self._ip(ind, ann, on)
        def go(j):
            o = np.zeros((nb // 2, 8))
            _lib.sim(_d(p), _i(ip), _d(self.cdf), ctypes.c_long(M // nb), nb // 2,
                     ctypes.c_uint64(10 * seed + j), _d(o)); return o
        with ThreadPoolExecutor(2) as ex:
            return np.vstack(list(ex.map(go, (0, 1))))

    def loss_pmf(self, ind):
        """Distribution of the contract loss (rungs) given an event."""
        k3 = 3 * np.arange(1, self.JN + 1); m = np.zeros(6 * self.JN + 10)
        if not ind: m[k3] = self.pk; return m
        off = np.round(k3 * self.basis * 2 / 3).astype(int) if self.basis > 0 else 2
        for e in (-1, 0, 1): np.add.at(m, k3 + e * off, self.pk / 3)
        return m

    def recoveries(self, ind, ann):
        """Exact recursion: G[y, R] = expected discounted recoveries from year y on, with R rungs
        of principal left.  Also returns the one-year attachment probability and expected loss."""
        L3, Ld3 = (3*self.LA, 3*self.LdA) if ann else (3*self.L, 3*self.Ld)
        W, Y, n = Ld3 - L3, int(round(self.T)), self.n
        q, m = 1 - exp(-self.lam / n), self.loss_pmf(ind)
        x, u, R = np.arange(len(m)), self.par / W, np.arange(W + 1); G = np.zeros((Y + 1, W + 1))
        if ann:
            cap = Ld3 + 1; ev = np.zeros(cap + 1)
            np.add.at(ev, np.minimum(np.where(x > self.f, x, 0), cap), m * q); ev[0] += 1 - q
            A = np.zeros(cap + 1); A[0] = 1; C = np.zeros((n + 1, W + 1)); py = np.clip(np.arange(cap+1) - L3, 0, W)
            for t in range(1, n + 1):
                B = np.convolve(A, ev); A = B[:cap + 1].copy(); A[cap] += B[cap + 1:].sum()
                pp = np.bincount(py, A, W + 1); C[t] = [(pp * np.minimum(R, j)).sum() for j in R]
            ap, el, inc = A[L3 + 1:].sum(), C[n][W] * u / self.par, np.diff(C, axis=0)
            for y in range(Y - 1, -1, -1):
                for j in R:
                    G[y, j] = sum(exp(-self.r*(t+1)/n) * inc[t, j] * u for t in range(n)) \
                              + exp(-self.r) * (pp * G[y + 1][j - np.minimum(R, j)]).sum()
        else:
            pp = np.bincount(np.clip(x - L3, 0, W), m * q, W + 1); pp[0] += 1 - q
            ap = 1 - (1 - q * m[L3 + 1:].sum()) ** n
            step = lambda g, d: d * np.array([(pp * (np.minimum(R, j)*u + g[j - np.minimum(R, j)])).sum() for j in R])
            g = np.zeros(W + 1)
            for _ in range(n): g = step(g, 1.)
            el = g[W] / self.par
            for y in range(Y - 1, -1, -1):
                g = G[y + 1].copy()
                for _ in range(n): g = step(g, exp(-self.r / n))
                G[y] = g
        return G, ap, el

    def scr(self, ind, ann, on, M=2_000_000, seed=7):
        """SCR_y = VaR 99.5% of the one-year loss development, for each year y."""
        Y = int(round(self.T)); q = 1 - exp(-self.lam / self.n)
        G = np.ascontiguousarray(self.recoveries(ind, ann)[0]) if on else np.zeros((Y + 1, 1))
        gross = np.array([sum(q*self.Ex*self.h*exp(-self.r*(t+1)/self.n) for t in range((Y-y)*self.n))
                          for y in range(Y + 1)], float)
        out = np.zeros((Y, M), np.float32); p, ip = self._p(0.), self._ip(ind, ann, on)
        _lib.ly(_d(p), _i(ip), _d(self.cdf), ctypes.c_long(M), ctypes.c_uint64(seed), _d(G), _d(gross),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return np.quantile(out, .995, axis=1)

    def coc(self, scr):
        """Cost of capital = c * sum of discounted SCR."""
        return self.c * sum(exp(-self.r * y) * v for y, v in enumerate(scr))


def critical_spreads(tr, ind, ann, M=2_000_000, seed=1, who=("inv", "E", "D", "V"), scr0=None, scr1=None):
    """Investor's minimum spread and the maximum spread shareholders (E), bondholders (D) and the
    firm (V = E + D) would pay.  Returns estimates and batch pseudo-values (for paired errors)."""
    v0 = tr.values(ind, ann, 0, 0., M, seed=seed)
    dRM = tr.coc(tr.scr(1, 0, 0) if scr0 is None else scr0) - tr.coc(tr.scr(ind, ann, 1) if scr1 is None else scr1)
    memo = {}
    def v1(s):
        s = round(s, 7)
        if s not in memo: memo[s] = tr.values(ind, ann, 1, s, M, seed=seed)
        return memo[s]
    gap = dict(inv=lambda o: o[:, 2] + o[:, 3] - tr.par,
               E=lambda o: o[:, 0] - v0[:, 0] + dRM,
               D=lambda o: o[:, 1] - v0[:, 1],
               V=lambda o: o[:, 0] + o[:, 1] - v0[:, 0] - v0[:, 1] + dRM)
    lo_hi = dict(inv=(0., .3), E=(-.05, .4), D=(.002, 2.5), V=(-.05, .5)); est, pseudo = {}, {}
    for w in who:
        g = lambda s: gap[w](v1(s)).mean()
        try: z = brentq(g, *lo_hi[w], xtol=5e-6, rtol=1e-5)
        except ValueError: est[w] = np.nan; pseudo[w] = np.full(40, np.nan); continue
        e = .002; slope = (g(z + e) - g(z - e)) / (2 * e)
        est[w] = z; pseudo[w] = z - gap[w](v1(z)) / slope
    est["dRM"] = dRM
    return est, pseudo


F24 = dict(V=1708.022, D=1236.77, r=.0464, lam=.261, s=1.791, h=16.13)     # thesis Tables 19-20
F25 = dict(V=2262.22, D=1533.19, r=.0417, lam=.257, s=1.836, h=22.42)      # thesis Tables 35-36
SPEC = {"2024-1 A": (F24, dict(T=3, L=16, Ld=23, par=215., LA=16, LdA=23, f=48, market=.0600, ap=.0192, el=.0158)),
        "2024-1 B": (F24, dict(T=3, L=11, Ld=15, par=130., LA=10, LdA=14, f=30, market=.0725, ap=.0269, el=.0234)),
        "2024-1 C": (F24, dict(T=2, L=7,  Ld=9,  par=75.,  LA=7,  LdA=9,  f=20, market=.0900, ap=.0364, el=.0332)),
        "2025-1 A": (F25, dict(T=3, L=20, Ld=23, par=150., LA=20, LdA=23, f=61, market=.0375, ap=.0133, el=.0122)),
        "2025-1 B": (F25, dict(T=3, L=10, Ld=20, par=200., LA=9,  LdA=19, f=7,  market=.0450, ap=.0257, el=.0184)),
        "2025-1 C": (F25, dict(T=3, L=5,  Ld=10, par=175., LA=5,  LdA=10, f=4,  market=.0650, ap=.0416, el=.0325))}

def tranche(name, **over):
    a, b = SPEC[name]; return Tranche(**{**a, **b, **over})


if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
    print(f"{M:,} paths.  Spreads in %.  Width = max. spread of the party - investor's minimum.")
    print(f"{'tranche':10}{'design':25}{'investor':>9}{'sharehold.':>11}{'firm':>8}{'width E':>9}{'width V':>9}{'market':>8}")
    for nm in SPEC:
        tr = tranche(nm)
        for d, i, a in DESIGNS:
            e, _ = critical_spreads(tr, i, a, M, who=("inv", "E", "V"))
            print(f"{nm:10}{d:25}{100*e['inv']:9.2f}{100*e['E']:11.2f}{100*e['V']:8.2f}"
                  f"{100*(e['E']-e['inv']):9.2f}{100*(e['V']-e['inv']):9.2f}{100*tr.market:8.2f}", flush=True)
