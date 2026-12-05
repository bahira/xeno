#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main
static uint64_t st=88172645463325252ULL;
static uint32_t rnd(void){ st^=st<<13; st^=st>>7; st^=st<<17; return (uint32_t)st; }

int main(void){
    size_t n=4096; float *d=malloc(n*4), *r=malloc(n*4);
    for(size_t i=0;i<n;i++) d[i]=1.0f*(float)sin(i*0.01);
    d[10]=NAN; d[11]=INFINITY; d[12]=-INFINITY; d[13]=-0.0f; d[14]=0.0f; d[15]=1.4e-45f; d[16]=3.4e38f;
    for(size_t i=17;i<n;i++){ uint32_t u=rnd(); memcpy(&d[i],&u,4); }
    uint8_t *c=malloc(n*8), *work=malloc(n*8);
    size_t cs=encode_mode5_f32_ar(d,n,c,work);
    decode_mode5_f32_ar(c,n,r,work);
    float a,b,cc; memcpy(&a,c,4); memcpy(&b,c+4,4); memcpy(&cc,c+8,4);
    printf("coeff %08x %08x %08x\n",f32_to_u32(a),f32_to_u32(b),f32_to_u32(cc));
    size_t bad[]={42,60,186,380,824};
    for(int q=0;q<5;q++){
        size_t i=bad[q];
        float pd=fmaf(a,d[i-1],fmaf(b,d[i-2],cc));
        float pr=fmaf(a,r[i-1],fmaf(b,r[i-2],cc));
        printf("i=%zu  d[i-1]=%08x r[i-1]=%08x | d[i-2]=%08x r[i-2]=%08x\n",
               i,f32_to_u32(d[i-1]),f32_to_u32(r[i-1]),f32_to_u32(d[i-2]),f32_to_u32(r[i-2]));
        printf("      pred_enc=%08x phi=%d   pred_dec=%08x phi=%d  same=%d\n",
               f32_to_u32(pd),phi_f32(f32_to_u32(pd)),f32_to_u32(pr),phi_f32(f32_to_u32(pr)),
               f32_to_u32(pd)==f32_to_u32(pr));
    }
    // try to reconstruct the exact zz used by encoder at i=42 and by decoder
    { size_t i=42;
      float pd=fmaf(a,d[i-1],fmaf(b,d[i-2],cc));
      uint32_t zzenc=zigzag32((int32_t)((uint32_t)phi_f32(f32_to_u32(d[i]))-(uint32_t)phi_f32(f32_to_u32(pd))));
      int32_t back=unzigzag32(zzenc);
      uint32_t recbits=inv_phi_f32((int32_t)((uint32_t)phi_f32(f32_to_u32(pd))+(uint32_t)back));
      printf("self-consistent enc/dec at i=42: rec=%08x orig=%08x %s\n",recbits,f32_to_u32(d[i]),
             recbits==f32_to_u32(d[i])?"OK":"MISMATCH");
      printf("d[42]=%08x phi=%d  pred=%08x phi=%d  zz=%u\n",f32_to_u32(d[i]),phi_f32(f32_to_u32(d[i])),
             f32_to_u32(pd),phi_f32(f32_to_u32(pd)),zzenc);
      printf("decoder got=%08x phi=%d\n",f32_to_u32(r[i]),phi_f32(f32_to_u32(r[i])));
      printf("phi diff orig-pred=%d ; phi diff got-pred=%d\n",
             (int)((uint32_t)phi_f32(f32_to_u32(d[i]))-(uint32_t)phi_f32(f32_to_u32(pd))),
             (int)((uint32_t)phi_f32(f32_to_u32(r[i]))-(uint32_t)phi_f32(f32_to_u32(pd))));
    }
    return 0;
}
