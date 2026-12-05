// Test du codec XENO-VID : lit un flux RGB24 brut, encode/décode, vérifie, mesure.
// usage: vid_test.exe fichier.rgb largeur hauteur [keyint]
#include "xeno_video.c"   // inclut xeno_full_suite.c (main renommé)

int main(int argc,char**argv){
    if(argc<4){ printf("usage: %s file.rgb W H [keyint]\n",argv[0]); return 1; }
    int w=atoi(argv[2]), h=atoi(argv[3]), key=argc>4?atoi(argv[4]):30;
    size_t raw=(size_t)w*h*3;
    FILE *f=fopen(argv[1],"rb"); if(!f){ perror("open"); return 1; }
    fseek(f,0,SEEK_END); size_t bytes=ftell(f); fseek(f,0,SEEK_SET);
    size_t nf=bytes/raw;
    uint8_t *frame=malloc(raw), *enc=malloc(raw*2+4096);
    uint8_t *buf[2]={malloc(raw),malloc(raw)};
    size_t total=0, largest=0; int bad=0, skips=0, ni=0, np=0, cur=0;
    double te=0, td=0;
    for(size_t i=0;i<nf;i++){
        if(fread(frame,1,raw,f)!=raw) break;
        const uint8_t *prev = (i%key==0)?NULL:buf[cur^1];
        uint8_t *out = buf[cur];
        double t0=now_sec();
        int es=xv_encode_frame(frame,w,h,prev,enc,(int)(raw*2+4096));
        double t1=now_sec();
        if(es<0){ printf("enc error frame %zu\n",i); return 2; }
        int rs=xv_decode_frame(enc,es,w,h,prev,out);
        double t2=now_sec();
        if(rs!=0){ printf("dec error frame %zu\n",i); return 3; }
        if(memcmp(frame,out,raw)!=0){ bad++; if(bad<=3) printf("  MISMATCH frame %zu\n",i); }
        te+=t1-t0; td+=t2-t1; total+=es; cur^=1;
        if((size_t)es>largest) largest=es;
        if(enc[0]==3) skips++; else if(enc[0]==0) ni++; else if(enc[0]==1) np++;
        if(i<2 || i==nf-1) printf("  frame %zu type=%u size=%d\n",i,enc[0],es);
    }
    fclose(f);
    printf("%dx%d  %zu frames (%zu B brut, keyint %d)\n",w,h,nf,nf*raw,key);
    printf("  types: I=%d P=%d skip=%d  |  compresse %zu B (%.2f%%), max trame %zu B\n",
           ni,np,skips,total,100.0*total/(nf*raw),largest);
    printf("  enc %.1f fps / %.1f MiB/s   dec %.1f fps / %.1f MiB/s\n",
           nf/te, (double)(nf*raw)/1048576.0/te, nf/td, (double)(nf*raw)/1048576.0/td);
    printf("  %s\n", bad?"ROUND-TRIP FAIL":"memcmp exact sur toutes les trames");
    free(frame); free(enc); free(buf[0]); free(buf[1]);
    return bad?4:0;
}
