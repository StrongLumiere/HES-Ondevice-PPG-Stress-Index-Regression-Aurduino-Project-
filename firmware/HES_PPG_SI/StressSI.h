#pragma once
#include <stdint.h>
#include <math.h>
#include <string.h>

// Native 64 Hz on ADC, USB and Bluetooth. Filter buffer uses 1/16 ADC units.
namespace HES {
constexpr int N=1920, PAD=21, L=N+2*PAD;
static int16_t data[L];
static uint8_t flags[(N+7)/8];
static uint16_t count, clipped;
static bool fault;
static float si, root30, estimate60, bpm;
static uint8_t intervals;

inline void reset() {
    count=clipped=0;
    fault=false;
    si=root30=estimate60=bpm=0;
    intervals=0;
}

// One ADC sample per filter input. Reject missing, repeated or extra samples.
inline void push(uint16_t index, uint16_t adc) {
    if (index!=count || count>=N || adc>1023) { fault=true; return; }
    if (adc==0 || adc>=1023) ++clipped;
    data[PAD+count++] = int16_t(adc * 16U);
}

// scipy.signal.butter(3,[0.5,5],fs=64, btype="bandpass", output="sos").
// Three transposed direct-form II sections. Round only between passes.
inline void filterPass(int pos, int step) {
    float x=data[pos];
    float a=.14985042631f*x, b=-.09899230014f*x;
    float c=-.15710311387f*x, d=c, e=0, f=0;
    for(int n=0;n<L;++n,pos+=step) {
        float u=.00725268756f*data[pos];
        float v=u+a;
        a=2*u+1.49161493716f*v+b; b=u-.67627550522f*v;
        float w=v+c;
        c=1.61327979120f*w+d; d=-v-.63324301618f*w;
        float y=w+e;
        e=-2*w+1.95527903030f*y+f; f=w-.95781731898f*y;
        if (!isfinite(y) || fabsf(y)>32766) {fault=true;return;}
        data[pos]=int16_t(y+(y>=0?.5f:-.5f));
    }
}

// Select order statistics without making a second 3840-byte buffer.
inline int16_t kth(const int16_t *x, int k) {
    int32_t lo=-32767, hi=32767;
    while(lo<hi) {
        int16_t mid=lo+(hi-lo)/2;
        int cnt=0;
        for(int i=0;i<N;++i) if(x[i]<=mid) ++cnt;
        if(cnt>k) hi=mid; else lo=int32_t(mid)+1;
    }
    return int16_t(lo);
}
inline bool marked(int i){return flags[i/8] & (1U<<(i%8));}
inline void mark(int i){flags[i/8] |= (1U<<(i%8));}
inline void clearFlag(int i){flags[i/8] &= ~(1U<<(i%8));}
inline bool prominent(const int16_t *x,int i,int step,int32_t threshold){
    for(int j=i+step;j>=0 && j<N;j+=step){
        if(x[j]>x[i]) break;
        if(int32_t(x[i])-x[j]>=threshold) return true;
    }
    return false;
}

// Return null on success; never report a number on a failed quality check.
inline const char *compute() {
    if(count!=N || fault) return "GAPS";
    if(clipped >= (N+99)/100) return "CLIPPING"; // >=1% (20 of 1920)
    int16_t *x=data+PAD;
    for(int j=1;j<=PAD;++j){
        x[-j]=2L*x[0]-x[j];
        x[N-1+j]=2L*x[N-1]-x[N-1-j];
    }
    filterPass(0,1);
    if(!fault) filterPass(L-1,-1);
    if(fault) return "FILTER";
    float span=.95f*(int32_t(kth(x,1823))-kth(x,96))
              +.05f*(int32_t(kth(x,1824))-kth(x,95));
    if(span<32) return "LOW_AMPLITUDE"; // 2 ADC counts, provisional
    int32_t threshold=long(ceilf(.25f*span));
    memset(flags,0,sizeof(flags));
    for(int i=1;i<N-1;++i){
        if(x[i]<=x[i-1]) continue;
        int j=i;
        while(j+1<N && x[j+1]==x[i]) ++j;
        if(j<N-1 && x[j+1]<x[i]) mark((i+j)/2);
        i=j;
    }
    // Largest candidate first, minimum distance ceil(0.30*64) = 20.
    uint16_t peaks[96];
    int used=0;
    while(true){
        int best=-1;
        for(int i=1;i<N-1;++i)
            if(marked(i) && (best<0 || x[i]>=x[best])) best=i;
        if(best<0) break;
        for(int j=best-19;j<=best+19;++j)
            if(j>=0 && j<N) clearFlag(j);
        if(prominent(x,best,-1,threshold) && prominent(x,best,1,threshold))
            peaks[used++]=best;
    }
    if(used<4) return "FEW_PEAKS";
    for(int i=0;i<used;++i) mark(peaks[i]);
    uint8_t hist[31]={0};
    int first=-1,last=-1,low=97,high=0;
    for(int i=0;i<N;++i) if(marked(i)){
        if(first<0) first=i;
        if(last>=0){
            int ticks=i-last;
            if(ticks<20 || ticks>96) return "PPI_RANGE";
            if(ticks<low) low=ticks;
            if(ticks>high) high=ticks;
            ++hist[ticks*20/64];
        }
        last=i;
    }
    if(last-first<1728) return "COVERAGE";
    if(high==low) return "ZERO_RANGE";
    int mode=0;
    for(int k=1;k<=30;++k) if(hist[k]>hist[mode]) mode=k;
    intervals=used-1;
    float mo=(mode+.5f)/20.f, amo=100.f*hist[mode]/intervals;
    float spread=(high-low)/64.f;
    si=amo/(2.f*mo*spread);
    root30=sqrtf(si);
    estimate60=.58699253f*root30+1.47260884f;
    bpm=3840.f*intervals/(last-first);
    return nullptr;
}
}
