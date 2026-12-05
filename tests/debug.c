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
    int diffs=0;
    for(size_t i=0;i<n;i++) if(memcmp(&d[i],&r[i],4)){
        if(diffs<10){ uint32_t a,b; memcpy(&a,&d[i],4); memcpy(&b,&r[i],4);
            printf("i=%zu orig=%08x (%.9g)  rec=%08x (%.9g)\n",i,a,d[i],b,r[i]); }
        diffs++;
    }
    printf("total diffs=%d / %zu, size=%zu\n",diffs,n,cs);

    // isolate: does tANS round-trip on each lane?
    size_t res_n=n-2, pad_n=(res_n+7)&~7ULL;
    uint8_t *lanes[4]; for(int p=0;p<4;p++) lanes[p]=malloc(pad_n);
    float a,b,cc; memcpy(&a,c,4); memcpy(&b,c+4,4); memcpy(&cc,c+8,4);
    printf("coeff a=%08x b=%08x c=%08x\n", f32_to_u32(a),f32_to_u32(b),f32_to_u32(cc));
    uint32_t phi_pred=f32_to_u32(fmaf(a,d[n-1],fmaf(b,d[n-2],cc)));
    printf("pred(last) bits=%08x phi=%d\n", phi_pred, phi_f32(phi_pred));
    free(d);free(r);free(c);free(work);for(int p=0;p<4;p++) free(lanes[p]);
    return 0;
}
