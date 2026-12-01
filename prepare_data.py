"""Prepare independently sampled SAR/GNSS station tables from archived sources.

Run from the experiment package: python prepare_data.py --event meinong
Raw files are archived unchanged in data/<event>/raw. Units of canonical
observations are meters, coordinates kilometers. No GNSS displacement is used
in SAR interpolation or eligibility. See data/<event>/provenance.json.
"""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pyproj import CRS, Transformer

BASE = Path(__file__).resolve().parent

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def sample_idw(sar, qxy, radius):
    """Use at most 3 nearest observations lying within radius kilometers."""
    d, ix = cKDTree(sar[['x_km','y_km']].values).query(qxy,k=3)
    w = np.where(d <= radius, 1/np.maximum(d,1e-8)**2, 0.)
    den=w.sum(1); ok=den>0
    w=np.divide(w,den[:,None],out=np.zeros_like(w),where=den[:,None]>0)
    los=(w*sar.los_m.values[ix]).sum(1)
    look=(w[:,:,None]*sar[['l_e','l_n','l_u']].values[ix]).sum(1)
    norms=np.linalg.norm(look,axis=1)
    look=np.divide(look,norms[:,None],out=np.full_like(look,np.nan),where=norms[:,None]>0)
    # RMS retains local point uncertainty without assuming neighboring pixels independent.
    sigma=np.sqrt((w*sar.sigma_m.values[ix]**2).sum(1))
    los[~ok]=np.nan; sigma[~ok]=np.nan
    return los,look,sigma,d[:,0],np.sum(w>0,axis=1),ix,w

def meinong(radius, output_name='meinong'):
    d=BASE/'data'/output_name; raw=BASE/'data'/'meinong'/'raw'
    d.mkdir(parents=True,exist_ok=True)
    g=pd.read_csv(raw/'gnss_data.csv')
    crs=CRS.from_proj4('+proj=tmerc +lat_0=22.94 +lon_0=120.59 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs')
    inv=Transformer.from_crs(crs,4326,always_xy=True)
    xy=g[['X','Y']].to_numpy(); lon,lat=inv.transform(xy[:,0]*1000,xy[:,1]*1000)
    fields=dict(station_id=np.array([f'MN{i+1:03d}' for i in range(len(g))]),xy_km=xy,
      lonlat=np.column_stack([lon,lat]),gnss=g[['ux','uy','uz']].to_numpy(),
      gnss_sigma=g[['sx','sy','sz']].to_numpy())
    samples=[]
    for tag,name in [('a','ascending_data.csv'),('d','descending_data.csv')]:
        src=pd.read_csv(raw/name)
        lo,la=inv.transform(src.X.values*1000,src.Y.values*1000)
        sar=pd.DataFrame(dict(x_km=src.X,y_km=src.Y,lon=lo,lat=la,
            los_m=src.los,sigma_m=src.sigma,l_e=src.lx,l_n=src.ly,l_u=src.lz))
        if output_name=='meinong':
            sar.to_csv(d/f'sar_{tag}.csv',index=False,float_format='%.12g')
        samples.append(sample_idw(sar,xy,radius))
    fields.update(los=np.stack([s[0] for s in samples],axis=1),
      look=np.stack([s[1] for s in samples],axis=1),
      los_sigma=np.stack([s[2] for s in samples],axis=1),
      distance_km=np.stack([s[3] for s in samples],axis=1),
      neighbor_count=np.stack([s[4] for s in samples],axis=1))
    eligible=np.isfinite(fields['los']).all(1)
    np.savez_compressed(d/'stations_all.npz',**fields,eligible=eligible)
    np.savez_compressed(d/'stations.npz',**{k:v[eligible] for k,v in fields.items()})
    source_counts={t:int((np.max(fields['distance_km'],axis=1)<=t).sum()) for t in [1,2,5,10]}
    meta={'event':'2016 Meinong earthquake','dataset':output_name,'raw_directory':str(Path('..')/'meinong'/'raw'),'n_stations':len(g),'n_eligible':int(eligible.sum()),
      'n_sar_ascending':8790,'n_sar_descending':10419,'max_distance_km':radius,
      'eligible_by_nearest_distance_km':source_counts,
      'sampling':'up to 3 nearest SAR samples within radius; inverse-square distance weighting; no GNSS values used',
      'los_sigma':'weighted RMS source point sigma; does not assume neighboring observations independent',
      'coordinates':'Native X/Y kilometers. Geographic coordinates inverted WGS84 transverse Mercator centered120.59E,22.94N,scale1,matching official demo GMT -Jt120.59/22.94/1:1 -C -Fe.',
      'station_id':'stable source-row IDs; original station names absent from source csv',
      'observation_units':'meters; look vectors dimensionless',
      'source':'Gentoo v0.1.3 https://zenodo.org/records/18850261 https://github.com/edszyman/Gentoo/tree/v0.1.3/demos/Meinong/data',
      'archive_version_note':'Zenodo18850261 metadata version0.1.1; archived filename and linked GitHub release arev0.1.3. All GitHubtag and Zenodoarchive files are byte-identical after removing archive root path.',
      'source_archive_md5':'3bc50dc785a5f8babed26ec160c17bfe',
      'source_archive_sha256':'dfcd423ccdc0218a84a2df79755f314d2f237a2ca105654c731657082e4c9dfe',
      'source_archive_root':'edszyman-Gentoo-63875bf/',
      'source_article':'10.1093/gji/ggag109','original_sar_article':'10.1785/0120250050',
      'gnss_origin':'Huang et al.2016,75three-component coseismic offsets; DOI10.1002/2016GL069351',
      'temporal_support':'Ascending12-day interferogram includes9days of postseismic deformation; descending24-day interferogram includes23days. GNSS represents coseismic offsets.',
      'license':'MIT from source repository; copy in raw/LICENSE.Gentoo',
      'raw_sha256':{p.name:digest(p) for p in raw.glob('*.csv')}}
    (d/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({'event':'meinong','eligible':int(eligible.sum()),'total':len(g),'thresholds':source_counts}))

def ridgecrest(radius):
    from scipy.io import netcdf_file
    d=BASE/'data'/'ridgecrest'; raw=d/'raw'
    gm=np.loadtxt(raw/'GPS_Mainshock.lldet');gf=np.loadtxt(raw/'GPS_Foreshock.lldet')
    if not np.allclose(gm[:,:2],gf[:,:2]):raise ValueError('GNSS rows not colocated')
    ll=gm[:,:2]; scale=np.array([111.32*np.cos(np.deg2rad(35.77)),111.32])
    xy=(ll-[-117.6,35.77])*scale
    fields=dict(station_id=np.array([f'RC{i+1:03d}' for i in range(len(gm))]),xy_km=xy,
       lonlat=ll,gnss=(gm[:,2:5]+gf[:,2:5])/1000,
       gnss_sigma=np.sqrt(gm[:,5:8]**2+gf[:,5:8]**2)/1000)
    tracks=[];geometry_audits={};map_audits={}
    for tag in ['a','d']:
        a=np.loadtxt(raw/f'sar_{tag}_downsample.txt')
        sx=(a[:,:2]-[-117.6,35.77])*scale
        sar=pd.DataFrame(dict(x_km=sx[:,0],y_km=sx[:,1],lon=a[:,0],lat=a[:,1],
            los_m=a[:,2],sigma_m=np.full(len(a),np.nan),l_e=a[:,3],l_n=a[:,4],l_u=a[:,5]))
        sar.to_csv(d/f'sar_{tag}_source_downsample.csv',index=False,float_format='%.12g')
        # Reconstruct slowly varying sensor geometry independently of displacement.
        def basis(q):
            x,y=q.T/100;return np.column_stack([x*0+1,x,y,x*x,x*y,y*y])
        P=basis(sx); lookcoef=np.linalg.lstsq(P,a[:,3:6],rcond=None)[0]
        hold=np.arange(len(a))%5==0
        testcoef=np.linalg.lstsq(P[~hold],a[~hold,3:6],rcond=None)[0]
        pred=P[hold]@testcoef;pred/=np.linalg.norm(pred,axis=1,keepdims=True)
        err=np.linalg.norm(pred-a[hold,3:6],axis=1)
        geometry_audits[tag]={'heldout_rms_vector_error':float(np.sqrt(np.mean(err**2))),
            'heldout_max_vector_error':float(err.max()),'polynomial_coefficients':lookcoef.tolist(),
            'source_lonlat_bbox':[a[:,:2].min(0).tolist(),a[:,:2].max(0).tolist()],
            'source_normalization_max_error':float(abs(np.linalg.norm(a[:,3:6],axis=1)-1).max())}
        with netcdf_file(raw/f'sar_{tag}.grd',mmap=False) as f:
            x=f.variables['x'][:].copy();y=f.variables['y'][:].copy();z=f.variables['z'][:].copy()
        station_pixels=set()
        los=np.full(len(ll),np.nan);look=np.full((len(ll),3),np.nan);dist=np.full(len(ll),np.inf);num=np.zeros(len(ll),int)
        for i,(lon,lat) in enumerate(ll):
            # Search at least10km to preserve radius sensitivity statistics.
            r=max(radius,10.); ix=np.where(abs(x-lon)*scale[0]<=r)[0];iy=np.where(abs(y-lat)*scale[1]<=r)[0]
            if not len(ix) or not len(iy):continue
            zz=z[np.ix_(iy,ix)];xx,yy=np.meshgrid(x[ix],y[iy]);dd=np.hypot((xx-lon)*scale[0],(yy-lat)*scale[1])
            dd[~np.isfinite(zz)]=np.inf
            order=np.argsort(dd,axis=None)[:3]; ddv=dd.ravel()[order]; dist[i]=ddv[0]
            keep=np.isfinite(ddv)&(ddv<=radius)
            if not keep.any():continue
            inds=order[keep]
            rr,cc=np.unravel_index(inds,zz.shape)
            station_pixels.update((int(iy[r0]),int(ix[c0])) for r0,c0 in zip(rr,cc))
            w=1/np.maximum(ddv[keep],1e-8)**2;w/=w.sum()
            los[i]=np.sum(w*zz.ravel()[inds]);num[i]=len(inds)
            pixll=np.column_stack([xx.ravel()[inds],yy.ravel()[inds]])
            pixlook=basis((pixll-[-117.6,35.77])*scale)@lookcoef
            pixlook/=np.linalg.norm(pixlook,axis=1,keepdims=True)
            look[i]=(w[:,None]*pixlook).sum(0);look[i]/=np.linalg.norm(look[i])
        # Uniform grid thinning retains full raster footprint, supplemented with
        # the original pixels used at known station coordinates. No labels enter.
        max_points=15000
        stride=max(1,int(np.ceil(np.sqrt(np.isfinite(z).sum()/max_points))))
        while True:
            rr,cc=np.nonzero(np.isfinite(z[::stride,::stride]))
            selected=set(zip((rr*stride).tolist(),(cc*stride).tolist())) | station_pixels
            if len(selected)<=max_points:break
            stride+=1
        ij=np.array(sorted(selected),dtype=int)
        mapll=np.column_stack([x[ij[:,1]],y[ij[:,0]]])
        mapxy=(mapll-[-117.6,35.77])*scale
        maplook=basis(mapxy)@lookcoef
        maplook/=np.linalg.norm(maplook,axis=1,keepdims=True)
        map_sar=pd.DataFrame(dict(x_km=mapxy[:,0],y_km=mapxy[:,1],lon=mapll[:,0],lat=mapll[:,1],
            los_m=z[ij[:,0],ij[:,1]],sigma_m=np.full(len(ij),np.nan),
            l_e=maplook[:,0],l_n=maplook[:,1],l_u=maplook[:,2]))
        map_sar.to_csv(d/f'sar_{tag}.csv',index=False,float_format='%.12g')
        map_audits[tag]={'n_points':len(ij),'grid_stride_pixels':stride,
            'n_station_neighbor_pixels':len(station_pixels),
            'approximate_grid_spacing_km':[float(abs(np.median(np.diff(x)))*scale[0]*stride),float(abs(np.median(np.diff(y)))*scale[1]*stride)],
            'selection':'finite original raster pixels on uniform grid plus original pixels used to sample station locations; no GNSS displacements used'}
        tracks.append((los,look,np.full(len(ll),np.nan),dist,num))
    fields.update(los=np.stack([s[0] for s in tracks],1),look=np.stack([s[1] for s in tracks],1),
      los_sigma=np.stack([s[2] for s in tracks],1),distance_km=np.stack([s[3] for s in tracks],1),
      neighbor_count=np.stack([s[4] for s in tracks],1))
    eligible=np.isfinite(fields['los']).all(1)
    np.savez_compressed(d/'stations_all.npz',**fields,eligible=eligible)
    np.savez_compressed(d/'stations.npz',**{k:v[eligible] for k,v in fields.items()})
    for tag,audit in geometry_audits.items():
        bounds=np.array(audit['source_lonlat_bbox'])
        outside=np.any((ll<bounds[0])|(ll>bounds[1]),axis=1)
        audit['eligible_stations_outside_source_geometry_bbox']=int(np.sum(outside&eligible))
        audit['eligible_station_count']=int(eligible.sum())
    counts={t:int((np.max(fields['distance_km'],axis=1)<=t).sum()) for t in [.2,.5,1,2,5,10]}
    meta={'event':'2019 Ridgecrest earthquake sequence','n_stations':len(gm),'n_eligible':int(eligible.sum()),
      'max_distance_km':radius,'eligible_by_nearest_distance_km':counts,
      'sampling':'up to3nearest finite original raster pixels within radius; inverse-square-distance weighting; no GNSS values used',
      'los_sigma':'NaN because source3475633does not provide per-pixel uncertainty. Original17107180LOS col8is a sampling ratio,not an uncertainty.',
      'gnss_sigma':'Quadrature sum of source foreshock/mainshock standard errors; assumes independence,while their cross-event correlation is unavailable.',
      'coordinates':'Local equirectangular distances with111.32km/degree andcos35.77 latitude factor,origin(-117.6,35.77)',
      'station_id':'stable row identifiers because archived names absent',
      'observation_units':'meters; look vectors dimensionless',
      'source_sar':'https://zenodo.org/records/3475633 DOI10.5281/zenodo.3475633; MD5archive07f66e9e041453c5c5b1bb975f4111e7',
      'source_gnss':'https://zenodo.org/records/17107180 DOI10.5281/zenodo.17107180; MD5archive090fc14d9fca52f9fd6d630ee310cd29',
      'source_articles':['10.1785/0220190299','10.1093/gji/ggaf427'],
      'source_processing':'Wang and Burgmann2020 pp2-3: Sentinel-1 interferograms flattened by polynomial fit to radar pixels farther than80km from mainshock epicenter; GNSS comparison follows. No GNSS datum fit described for these Sentinel-1 products. GNSS-tied CSK products are not used.',
      'processing_reference':'https://seismo.berkeley.edu/~burgmann/RESEARCH/Ridgecrest/Wang_SRL2020.pdf',
      'temporal_support':'ASC64 2019-07-04/2019-07-10;DES71 2019-07-04/2019-07-16. GNSS foreshock+mainshock offsets summed. Radar includes unequal early postseismic intervals.',
      'geometry':'Quadratic2Dfit to original source look vectors, evaluated at sampled pixels and normalized. Geometry-only fit uses no displacements. Holdout validation every5thsource row.',
      'geometry_audits':geometry_audits,'map_sampling':map_audits,'license':'CC BY4.0 for both source datasets',
      'raw_sha256':{p.name:digest(p) for p in raw.iterdir() if p.is_file()}}
    (d/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({'event':'ridgecrest','eligible':int(eligible.sum()),'total':len(gm),'thresholds':counts}))


def meinong_radius1(radius):
    """Re-sample original SAR nodes at 1 km without changing primary files."""
    meinong(1., output_name='meinong_radius1')

def ridgecrest_geometry_domain(radius):
    """Filter primary stations to the bounding boxes of both geometry sources."""
    src=BASE/'data'/'ridgecrest'; dest=BASE/'data'/'ridgecrest_geometry_domain'
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(src/'stations.npz',allow_pickle=False) as f:
        fields={k:f[k] for k in f.files}
    eligible=np.ones(len(fields['station_id']),bool)
    bounds={}
    for tag in ['a','d']:
        a=np.loadtxt(src/'raw'/f'sar_{tag}_downsample.txt')
        lo=a[:,:2].min(0);hi=a[:,:2].max(0)
        eligible &= np.all((fields['lonlat']>=lo)&(fields['lonlat']<=hi),axis=1)
        bounds[tag]=[lo.tolist(),hi.tolist()]
    np.savez_compressed(dest/'stations.npz',**{k:v[eligible] for k,v in fields.items()})
    meta={'event':'2019 Ridgecrest earthquake sequence', 'dataset':'ridgecrest_geometry_domain',
          'derived_from':'../ridgecrest/stations.npz','primary_sha256':digest(src/'stations.npz'),
          'n_eligible':int(eligible.sum()),'n_primary':len(eligible),
          'filter':'Station geographic coordinates inside bounding boxes of both original look-vector sources; no displacement values used',
          'source_geometry_bounds':bounds,'source_metadata':'../ridgecrest/provenance.json',
          'excluded_station_ids':fields['station_id'][~eligible].tolist(),
          'limitations':'Bounds filter reduces geometry extrapolation; it does not prove interpolation inside the irregular source-point convex hull or eliminate geometry approximation error.'}
    (dest/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({'event':'ridgecrest_geometry_domain','eligible':int(eligible.sum()),'total':len(eligible)}))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--event',default='meinong',choices=['meinong','ridgecrest','meinong_radius1','ridgecrest_geometry_domain']);ap.add_argument('--radius-km',type=float,default=2.)
    args=ap.parse_args();globals()[args.event](args.radius_km)
