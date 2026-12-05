#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main
int main(void){
    uint32_t pays[4]={0x7f86ead9u,0x7fa12345u,0x7fc0beefu,0x7fdead01u};
    for(int k=0;k<2;k++){
        size_t n=12000; float *d=malloc(n*4), *r=malloc(n*4);
        for(size_t i=0;i<n;i++) d[i]=1.5f*(float)sin(i*0.02f)+0.01f*(float)(i%7);
        if(k==0){ memcpy(&d[9000],&pays[0],4); }
        else { for(int j=0;j<4;j++) memcpy(&d[9000+j],&pays[j],4); }
        uint8_t *c=malloc(n*6+65536); uint8_t mode=0;
        size_t cs=xeno_compress_auto((uint8_t*)d,n*4,c,&mode);
        xeno_decompress_auto(c,cs,(uint8_t*)r);
        int bad=0; size_t first=n; for(size_t i=0;i<n;i++) if(memcmp(&d[i],&r[i],4)){ if(first==n) first=i; bad++; }
        printf("%s: mode %u, ratio %.1f%%, %d wrong (first at %zu)  %s\n",
               k==0?"1 non-canonical NaN @9000":"4 non-canonical NaNs @9000",
               mode,100.0*cs/(n*4.0),bad,first,bad?"DATA CORRUPTION":"ok");
        free(d);free(r);free(c);
    }
    return 0;
}
