"""Observable/null-space regression and honest finite-rank calibration.

All displacements are meters, coordinates kilometers. Functions never access
calibration/test reference labels when fitting centers or scale models.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import chi2


def geometry(look):
    """Right inverse, consistently oriented null unit vector, row-space projector."""
    a = np.asarray(look, float)
    gram = a @ np.swapaxes(a, -1, -2)
    if np.any(np.linalg.det(gram) < 1e-7):
        raise ValueError('Degenerate two-look geometry')
    g = np.swapaxes(a, -1, -2) @ np.linalg.inv(gram)
    n = np.cross(a[:, 0], a[:, 1])
    n /= np.linalg.norm(n, axis=1)[:, None]
    n *= np.where(n[:, 1] < 0, -1., 1.)[:, None]
    return g, n, g @ a


def conformal_quantile(scores, alpha=.1):
    s = np.asarray(scores, float)
    if s.ndim != 1 or not np.isfinite(s).all() or not 0 < alpha < 1:
        raise ValueError('Finite one-dimensional scores and 0<alpha<1 required')
    k = int(np.ceil((len(s) + 1) * (1-alpha)))
    return np.inf if k > len(s) else float(np.partition(s, k-1)[k-1])


class ScalarGP:
    """Small exact Matern-3/2 GP, train-only marginal-likelihood fitting."""
    def fit(self, x, y, measurement_sigma):
        self.x = np.asarray(x, float)
        self.offset = float(np.mean(y))
        self.y = np.asarray(y, float) - self.offset
        self.measurement_var = np.maximum(np.asarray(measurement_sigma)**2, 1e-10)
        d = cdist(self.x, self.x)
        span = max(float(np.max(d)), 1.)
        std = max(float(np.std(y)), .001)
        bounds = [(np.log(std*.1), np.log(std*10)),
                  (np.log(max(span*.015,.1)),np.log(span*3)),
                  (np.log(.0001),np.log(max(std,.003)))]
        def objective(z):
            amp,ell,nug = np.exp(z)
            r=np.sqrt(3)*d/ell
            K=amp**2*(1+r)*np.exp(-r)
            K.flat[::len(K)+1] += self.measurement_var + nug**2 + 1e-12
            try:
                cf=cho_factor(K,lower=True,check_finite=False)
                a=cho_solve(cf,self.y,check_finite=False)
                return .5*self.y@a + np.log(np.diag(cf[0])).sum() + .5*len(y)*np.log(2*np.pi)
            except np.linalg.LinAlgError:
                return 1e30
        fits=[]
        for frac in [.12,.5]:
            z0=np.log([std,span*frac,max(std*.1,.0002)])
            z0=np.clip(z0,np.array(bounds)[:,0],np.array(bounds)[:,1])
            fits.append(minimize(objective,z0,method='L-BFGS-B',bounds=bounds,options={'maxiter':400,'ftol':1e-9}))
        fit=min(fits,key=lambda f:f.fun)
        selected=next(i for i,f in enumerate(fits) if f is fit)
        bound_array=np.asarray(bounds)
        self.optimization={'maxiter':400,'selected_start':selected,'starts':[
            {'success':bool(f.success),'message':str(f.message),'iterations':int(f.nit),
             'objective':float(f.fun),'parameters':np.exp(f.x).tolist(),
             'at_bound':(np.minimum(np.abs(f.x-bound_array[:,0]),np.abs(f.x-bound_array[:,1]))<1e-6).tolist()}
            for f in fits]}
        self.amp,self.ell,self.nug=np.exp(fit.x)
        r=np.sqrt(3)*d/self.ell
        K=self.amp**2*(1+r)*np.exp(-r)
        K.flat[::len(K)+1] += self.measurement_var + self.nug**2 + 1e-12
        self.cf=cho_factor(K,lower=True,check_finite=False)
        self.weights=cho_solve(self.cf,self.y,check_finite=False)
        return self
    def predict(self,x,measurement_sigma=None):
        r=np.sqrt(3)*cdist(np.asarray(x),self.x)/self.ell
        k=self.amp**2*(1+r)*np.exp(-r)
        mean=self.offset+k@self.weights
        v=self.amp**2-np.sum(k*cho_solve(self.cf,k.T,check_finite=False).T,axis=1)
        v=np.maximum(v,0)+self.nug**2
        if measurement_sigma is not None:
            v+=np.asarray(measurement_sigma)**2
        return mean,np.sqrt(np.maximum(v,1e-10))


def robust_plane(X,y):
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    for _ in range(10):
        r=y-X@beta
        s=max(1.4826*np.median(np.abs(r-np.median(r))),.001)
        w=np.minimum(1.,1.5*s/np.maximum(np.abs(r),1e-12))
        beta=np.linalg.lstsq(X*np.sqrt(w[:,None]),y*np.sqrt(w),rcond=None)[0]
    return beta


@dataclass
class Prediction:
    mean: np.ndarray
    obs_cov: np.ndarray
    null: np.ndarray
    null_scale: np.ndarray
    look: np.ndarray
    los_cov: np.ndarray
    gp_only: np.ndarray
    zero_n: np.ndarray
    corrected_los: np.ndarray
    gp_parameters: np.ndarray
    gp_diagnostics: list | None = None
    @property
    def full_cov(self):
        return self.obs_cov+self.null_scale[:,None,None]**2*self.null[:,:,None]*self.null[:,None,:]


def fit_predict(data,train,query=None):
    """Fit datum/scale/GP using `train` reference values; query defaults all sites."""
    q=data if query is None else query
    tr=np.asarray(train)
    x=data['xy_km']; gref=data['gnss']; look=data['look']; y=data['los']
    G,n,P=geometry(look)
    Gq,nq,Pq=geometry(q['look'])
    center=np.mean(x[tr],axis=0)
    spread=np.maximum(np.std(x[tr],axis=0),1.)
    X=np.column_stack([np.ones(len(x)),(x-center)/spread])
    Xq=np.column_stack([np.ones(len(q['xy_km'])),(q['xy_km']-center)/spread])
    mismatch=np.einsum('nij,nj->ni',look,gref)-y
    beta=np.column_stack([robust_plane(X[tr],mismatch[tr,j]) for j in range(2)])
    ycorr=y+X@beta
    yq=q['los']+Xq@beta
    err=mismatch[tr]-X[tr]@beta
    cov=err.T@err/max(len(tr)-3,1)
    # Shrinkage and an instrument-scale floor stabilize small training networks.
    raw_floor=data.get('los_sigma',np.full_like(y,.003))[tr]**2
    floor=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else .003**2 for v in raw_floor.T])
    floor=np.where(np.isfinite(floor),floor,.003**2)
    cov=.9*cov+.1*np.diag(np.diag(cov))+np.diag(np.maximum(floor,1e-8))
    leverage=np.einsum('ni,ij,nj->n',Xq,np.linalg.pinv(X[tr].T@X[tr]),Xq)
    sig=(1+leverage[:,None,None])*cov[None]
    C=Gq@sig@np.swapaxes(Gq,1,2)
    # Scalar learning is confined to the unresolved null direction.
    yn=np.einsum('ni,ni->n',n,gref)
    sn=np.sqrt(np.sum((n*data['gnss_sigma'])**2,axis=1))
    snq=np.sqrt(np.sum((nq*q.get('gnss_sigma',np.zeros_like(nq)))**2,axis=1))
    gp=ScalarGP().fit(x[tr],yn[tr],sn[tr])
    mn,sn_pred=gp.predict(q['xy_km'],snq)
    observable=np.einsum('nij,nj->ni',Gq,yq)
    mu=observable+nq*mn[:,None]
    zero=np.zeros_like(mu)
    eu=np.linalg.solve(q['look'][:,:,[0,2]],yq)
    zero[:,0]=eu[:,0];zero[:,2]=eu[:,1]
    gpo=np.empty_like(mu)
    diagnostics=[dict(component='null',**gp.optimization)]
    for j in range(3):
        gj=ScalarGP().fit(x[tr],gref[tr,j],data['gnss_sigma'][tr,j])
        gpo[:,j]=gj.predict(q['xy_km'])[0]
        diagnostics.append(dict(component=['east','north','up'][j],**gj.optimization))
    return Prediction(mu,C,nq,sn_pred,q['look'],sig,gpo,zero,yq,
                      np.array([gp.amp,gp.ell,gp.nug]),gp_diagnostics=diagnostics)


def score_components(pred,truth):
    r=np.asarray(truth)-pred.mean
    lr=np.einsum('nij,nj->ni',pred.look,r)
    ro=np.sqrt(np.maximum(np.einsum('ni,nij,nj->n',lr,np.linalg.inv(pred.los_cov),lr),0))
    rn=np.abs(np.einsum('ni,ni->n',pred.null,r))/pred.null_scale
    return r,ro,rn


def calibrate_regions(pred,truth,cal,alpha=.1):
    """All methods share the fitted center. Widths are exact coordinate supports."""
    r,ro,rn=score_components(pred,truth)
    cal=np.asarray(cal)
    so=np.sqrt(np.maximum(np.diagonal(pred.obs_cov,axis1=1,axis2=2),0))
    sn=np.abs(pred.null)*pred.null_scale[:,None]
    sd=np.sqrt(so**2+sn**2)
    scalar=np.sqrt(np.trace(pred.full_cov,axis1=1,axis2=2)/3)
    methods={}
    def add(name,scores,halfwidth,q):
        methods[name]={'scores':scores,'q':q,'halfwidth':halfwidth,'inside':scores<=q}
    sp=np.maximum(ro,rn);qp=conformal_quantile(sp[cal],alpha)
    add('OAC-product',sp,qp*(so+sn),qp)
    sh=ro+rn;qh=conformal_quantile(sh[cal],alpha)
    add('OAC-hull',sh,qh*np.maximum(so,sn),qh)
    se=np.hypot(ro,rn);qe=conformal_quantile(se[cal],alpha)
    add('Aligned-ellipsoid',se,qe*sd,qe)
    si=np.linalg.norm(r,axis=1)/scalar;qi=conformal_quantile(si[cal],alpha)
    add('Isotropic-ball',si,np.broadcast_to((qi*scalar)[:,None],r.shape),qi)
    sc=np.max(np.abs(r)/sd,axis=1);qc=conformal_quantile(sc[cal],alpha)
    add('Cartesian-max',sc,qc*sd,qc)
    qg=float(np.sqrt(chi2.ppf(1-alpha,3)))
    add('Formal-Gaussian',se,qg*sd,qg)
    qs=np.array([conformal_quantile(np.abs(r[cal,j])/sd[cal,j],alpha/3) for j in range(3)])
    hw=qs[None]*sd
    methods['Bonferroni-box']={'scores':np.max(np.abs(r)/np.maximum(hw,1e-30),axis=1),'q':1.,'halfwidth':hw,'inside':np.all(np.abs(r)<=hw,axis=1)}
    return methods


def metrics(mean,truth,halfwidth,inside,alpha=.1):
    r=truth-mean
    cert=np.abs(mean)>halfwidth
    wrong=cert & (np.sign(mean)!=np.sign(truth))
    issued=np.any(cert,axis=1);wrong_any=np.any(wrong,axis=1)
    scores=2*halfwidth+(2/alpha)*np.maximum(np.abs(r)-halfwidth,0)
    out={'joint_coverage':float(np.mean(inside)),
         'envelope_coverage':float(np.mean(np.all(np.abs(r)<=halfwidth,axis=1))),
         'rmse_vector_mm':float(1000*np.sqrt(np.mean(np.sum(r*r,axis=1)))),
         'certificate_any':float(issued.mean()),'wrong_any':float(wrong_any.mean()),
         'wrong_conditional':float(wrong_any.sum()/max(issued.sum(),1))}
    for j,label in enumerate(['east','north','up']):
        out[f'width_{label}_mm']=float(2000*np.mean(halfwidth[:,j]))
        out[f'coverage_{label}']=float(np.mean(np.abs(r[:,j])<=halfwidth[:,j]))
        out[f'rmse_{label}_mm']=float(1000*np.sqrt(np.mean(r[:,j]**2)))
        out[f'interval_score_{label}_mm']=float(1000*np.mean(scores[:,j]))
        out[f'certificate_{label}']=float(np.mean(cert[:,j]))
        out[f'wrong_{label}']=float(np.mean(wrong[:,j]))
    return out
