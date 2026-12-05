#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main

int main(void){
    const char *files[]={"telemetry.bin","trajectory.f32","logs.json","argparse.py","stdlib_text.txt","dna.txt","image.rgb"};
    size_t total_raw=0,total_c=0;
    for(int f=0;f<7;f++){
        char path[256]; snprintf(path,sizeof path,"corpus/%s",files[f]);
        FILE *fp=fopen(path,"rb"); if(!fp){ printf("cannot open %s\n",path); return 1; }
        fseek(fp,0,SEEK_END); long n=ftell(fp); fseek(fp,0,SEEK_SET);
        uint8_t *d=malloc(n), *c=malloc((size_t)n*3+65536), *r=malloc(n);
        if(fread(d,1,n,fp)!=(size_t)n){ printf("read err\n"); return 1; } fclose(fp);
        uint8_t mode=0; size_t cs=xeno_compress_auto(d,n,c,&mode);
        size_t rd=xeno_decompress_auto(c,cs,r);
        int ok=(rd==(size_t)n)&&memcmp(d,r,n)==0;
        printf("%-18s %7ld -> %7zu (%6.2f%%) m=%u %s\n",files[f],n,cs,100.0*cs/n,mode,ok?"OK":"FAIL");
        total_raw+=n; total_c+=cs;
        if(!ok) return 2;
        free(d);free(c);free(r);
    }
    printf("TOTAL              %7zu -> %7zu (%6.2f%%)\n",total_raw,total_c,100.0*total_c/total_raw);
    return 0;
}
