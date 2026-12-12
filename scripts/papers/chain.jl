# 保存复本重叠及随机数状态，支持从最近的断点恢复。
# Save replica overlaps and random state for checkpoint recovery.
include("engine.jl")
using Dates
function runchain(z,b,seed,w,n,id)
 path="chen/"*id
 isfile(path*".done") && return
 p,sp,g=init(8,b,z,seed)
 initial=copy(sp.bond)
 q=Vector{Int16}(undef,n); i=0; seconds=0.; acc=0
 if isfile(path*".state")
  i,sp,g,rng,seconds,acc,q0=deserialize(path*".state")
  q[1:length(q0)]=q0; copy!(Random.default_rng(),rng)
 end
 println(now()," ",id," ",i,"/",w+n);flush(stdout)
 while i<w+n
  last=min(w+n,i+(z==0 ? 100000 : 500),i<w ? w : w+n)
  dt=@elapsed for j=i+1:last
   a=sweep(p,sp,g,z)
   if j>w
    acc+=a
    q[j-w]=sum(view(g,:,:,:,1).*view(g,:,:,:,2))
   end
  end
  if i>=w; seconds+=dt; end
  i=last
  serialize(path*".tmp",(i,sp,g,copy(Random.default_rng()),seconds,acc,q[1:max(i-w,0)]))
  mv(path*".tmp",path*".state";force=true)
  open(path*".progress","w") do f; println(f,i," ",w+n," ",now());end
 end
 write(path*".i16",q);write(path*".bonds",Int8.(initial))
 open(path*".done","w") do f;println(f,seconds/n," ",acc/(2*n*(9-z)));end
 println(now()," finished ",id);flush(stdout)
end
for line in eachline(ARGS[1])
 z,b,s,w,n,id=split(line)
 runchain(parse(Int,z),parse(Float64,b),parse(Int,s),parse(Int,w),parse(Int,n),id)
end
