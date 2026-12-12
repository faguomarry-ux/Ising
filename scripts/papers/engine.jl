# 用完整能量差校正单层或双层条件提议。
# Correct one- or two-layer proposals using the full energy difference.
using Random, LinearAlgebra, Serialization
include("TNMCMC/src/Para.jl")
include("TNMCMC/src/Spin.jl")
include("TNMCMC/src/Metro.jl")
copybond(t,a,b,c)=[t[l,l,l,l]*a[i,l]*b[j,l]*c[k,l] for i in axes(a,1),j in axes(b,1),k in axes(c,1),l in axes(t,4)]
function eatrow(m,w)
 a,b,j,c=size(w); i,k,_=size(m)
 r=reshape(m,:,j)*reshape(permutedims(w,(3,1,2,4)),j,:)
 permutedims(reshape(r,i,k,a,b,c),(3,1,4,2,5))
end
function rightenv(m,f,w)
 v=reshape(m,:,length(f))*f
 @assert length(v)==size(w,2)
 reshape(reshape(permutedims(w,(1,3,2)),:,length(v))*v,size(w,1),1,size(w,3))
end
include("tensor_fixed.jl")
function init(L,b,z,seed)
 foreach(empty!,COPY_TENSOR_CACHE_THR); foreach(empty!,SUPERSPIN_BOND_CACHE_THR)
 p=Parament("FBC",b,0.5,L,L,max(z,1),L,L,3,4,1,1,1,1,2,seed,0)
 sp=Spin(p); Random.seed!(seed); InitBondFBC(p,sp)
 Random.seed!(seed+100000z+round(Int,b*1000))
 p,sp,rand([-1,1],L,L,L,2)
end
function sweep(p,sp,g,z)
 if z==0
  Metropolis(p,sp,g,p.Beta); return 0
 end
 acc=0
 for r=1:2, i=1:p.L-z+1
  old=g[:,:,:,r]; t=Tensor(p.chi,z,p.L,p.L)
  InitTensor(i,1,1,p,sp,old,t)
  _,lo,_=TNMH_oe(p,sp,t,old,i,1,1,true)
  new,ln,_=TNMH_oe(p,sp,t,copy(old),i,1,1)
  @assert old==view(g,:,:,:,r)
  if log(rand()) < p.Beta*(GetEnergy(p,sp,old)-GetEnergy(p,sp,new))+lo-ln
   g[:,:,:,r]=new; acc+=1
  end
 end
 flip_model!(sp,g)
 acc
end
function check()
 for z=1:2
  p,sp,g=init(2,0.8,z,17)
  t=Tensor(4,z,2,2); a=g[:,:,:,1]; InitTensor(1,1,1,p,sp,a,t)
  lp=Float64[]; h=Float64[]
  for k=0:2^(4z)-1
   a[1:z,:,:]=reshape(get_spin_config_from_index(k,4z),z,2,2)
   push!(lp,TNMH_oe(p,sp,t,copy(a),1,1,1,true)[2])
   push!(h,GetEnergy(p,sp,a))
  end
  println(z," normalization=",sum(exp.(lp))," spread=",extrema(lp+0.8h))
  @assert abs(sum(exp.(lp))-1)<1e-10
  @assert maximum(lp+0.8h)-minimum(lp+0.8h)<1e-9
  p,sp,g=init(8,0.9,z,17)
  e=GetEnergy(p,sp,g[:,:,:,1]); flip_model!(sp,g); @assert GetEnergy(p,sp,g[:,:,:,1])==e
  sweep(p,sp,g,z)
  @time println(sum(sweep(p,sp,g,z) for _=1:10))
 end
end
