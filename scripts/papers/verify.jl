# 检查断点回放和给定构型的提议概率。
# Check checkpoint replay and the proposal probability of a fixed configuration.
include("engine.jl")
function verify(z)
 p,sp,g=init(8,.8,z,17)
 sweep(p,sp,g,z)
 buf=IOBuffer()
 serialize(buf,(sp,g,copy(Random.default_rng())))
 a=sweep(p,sp,g,z)
 seekstart(buf)
 sp2,g2,rng=deserialize(buf)
 copy!(Random.default_rng(),rng)
 b=sweep(p,sp2,g2,z)
 @assert g2==g && a==b && sp.bond==sp2.bond
 println("checkpoint replay OK z=",z)
 if z>0
  t=Tensor(p.chi,z,8,8); x=g[:,:,:,1]
  InitTensor(1,1,1,p,sp,x,t)
  y,ly,_=TNMH_oe(p,sp,t,copy(x),1,1,1)
  _,ly2,_=TNMH_oe(p,sp,t,copy(y),1,1,1,true)
  @assert abs(ly-ly2)<1e-10
  println("forced logq OK z=",z," diff=",abs(ly-ly2))
 end
end
for z in 0:2;verify(z);end
