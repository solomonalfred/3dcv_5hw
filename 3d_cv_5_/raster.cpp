// CPU z-buffer for checking the exported photographic textures in source-camera views.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void draw(const float* vertices, const uint32_t* faces, int count,
                     const float* attrs, const uint8_t* tex, int tw, int th,
                     uint8_t* image, float* buffer, int width, int height, int cull_back) {
    for (int face=0; face<count; ++face) {
        const auto* ids=faces+3*face;
        const float *a=vertices+3*ids[0], *b=vertices+3*ids[1], *c=vertices+3*ids[2];
        if (std::min({a[2],b[2],c[2]})<=0.05f) continue;
        float area=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1]);
        if ((cull_back && area>0) || std::abs(area)<1e-6f) continue;
        int left=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]})));
        int right=std::min(width-1,(int)std::ceil(std::max({a[0],b[0],c[0]})));
        int top=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]})));
        int bottom=std::min(height-1,(int)std::ceil(std::max({a[1],b[1],c[1]})));
        for(int y=top;y<=bottom;++y) for(int x=left;x<=right;++x) {
            float v=((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/area;
            float w=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/area;
            float u=1-v-w;
            if(std::min({u,v,w})<0) continue;
            u/=a[2]; v/=b[2]; w/=c[2];
            float depth=1/(u+v+w);
            int k=y*width+x;
            if(depth>=buffer[k]) continue;
            buffer[k]=depth;
            auto interp=[&](int channel,int stride) {
                return depth*(u*attrs[stride*ids[0]+channel]+v*attrs[stride*ids[1]+channel]+w*attrs[stride*ids[2]+channel]);
            };
            if(tw) {
                float tx=std::clamp(interp(0,2)*tw-.5f,0.f,float(tw-1));
                float ty=std::clamp(interp(1,2)*th-.5f,0.f,float(th-1));
                int ix=int(tx),iy=int(ty),jx=std::min(ix+1,tw-1),jy=std::min(iy+1,th-1);
                float dx=tx-ix,dy=ty-iy;
                for(int ch=0;ch<3;++ch) {
                    auto pixel=[&](int i,int j){return tex[3*(j*tw+i)+ch];};
                    image[3*k+ch]=std::lround((1-dy)*((1-dx)*pixel(ix,iy)+dx*pixel(jx,iy))+dy*((1-dx)*pixel(ix,jy)+dx*pixel(jx,jy)));
                }
            } else {
                for(int ch=0;ch<3;++ch) {
                    float lin=std::clamp(interp(ch,3),0.f,1.f);
                    image[3*k+ch]=std::lround(255*(lin<=.0031308f?12.92f*lin:1.055f*std::pow(lin,1/2.4f)-.055f));
                }
            }
        }
    }
}
