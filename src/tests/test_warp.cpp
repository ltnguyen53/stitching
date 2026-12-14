
#include "stitch/warp_blend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
using namespace stitch;

Mat3 multiply(const Mat3& a, const Mat3& b) {
    Mat3 c;
    c.v.fill(0.0);
    for (int r=0;r<3;++r)
        for (int k=0;k<3;++k)
            for (int col=0;col<3;++col)
                c(r,col)+=a(r,k)*b(k,col);
    return c;
}

std::array<double,3> sample(const Image& image,double x,double y) {
    const int x0=std::clamp(static_cast<int>(std::floor(x)),0,image.width-1);
    const int y0=std::clamp(static_cast<int>(std::floor(y)),0,image.height-1);
    const int x1=std::min(x0+1,image.width-1), y1=std::min(y0+1,image.height-1);
    const double dx=x-x0,dy=y-y0;
    std::array<double,3> out{};
    for (int c=0;c<3;++c) {
        const double p00=image.pixel(x0,y0)[c],p10=image.pixel(x1,y0)[c];
        const double p01=image.pixel(x0,y1)[c],p11=image.pixel(x1,y1)[c];
        out[c]=(1-dy)*((1-dx)*p00+dx*p10)+dy*((1-dx)*p01+dx*p11);
    }
    return out;
}

Mat3 rotationHomography(int width,int height,double focal,double yaw) {
    const double cx=(width-1)*0.5,cy=(height-1)*0.5;
    Mat3 k,ki,r;
    k.v={focal,0,cx,0,focal,cy,0,0,1};
    ki.v={1/focal,0,-cx/focal,0,1/focal,-cy/focal,0,0,1};
    const double c=std::cos(yaw),s=std::sin(yaw);
    r.v={c,0,s,0,1,0,-s,0,c};
    return multiply(multiply(k,r),ki);
}

Image makeTexturedImage(int width,int height) {
    Image image;
    image.width=width; image.height=height;
    image.pixels.resize(static_cast<std::size_t>(width)*height*3);
    for (int y=0;y<height;++y) for (int x=0;x<width;++x) {
        const bool checker=((x/9)+(y/11))%2==0;
        auto* p=image.pixel(x,y);
        p[0]=static_cast<std::uint8_t>(std::clamp(40+(x*3+y)%160+(checker?25:-15),0,255));
        p[1]=static_cast<std::uint8_t>(std::clamp(35+(x+y*2)%170+(checker?-10:20),0,255));
        p[2]=static_cast<std::uint8_t>(std::clamp(50+(x*2+y*3)%150,0,255));
    }
    return image;
}

Image renderRotatedView(const Image& reference,const Mat3& h_b_to_a) {
    Image bview;
    bview.width=reference.width; bview.height=reference.height;
    bview.pixels.assign(reference.pixels.size(),0);
    for (int y=0;y<bview.height;++y) for (int x=0;x<bview.width;++x) {
        const double z=h_b_to_a(2,0)*x+h_b_to_a(2,1)*y+h_b_to_a(2,2);
        const double ax=(h_b_to_a(0,0)*x+h_b_to_a(0,1)*y+h_b_to_a(0,2))/z;
        const double ay=(h_b_to_a(1,0)*x+h_b_to_a(1,1)*y+h_b_to_a(1,2))/z;
        if (ax<0 || ay<0 || ax>reference.width-1 || ay>reference.height-1) continue;
        const auto rgb=sample(reference,ax,ay);
        auto* dst=bview.pixel(x,y);
        for (int channel=0;channel<3;++channel)
            dst[channel]=static_cast<std::uint8_t>(std::lround(rgb[channel]));
    }
    return bview;
}
}

int main() {
    constexpr int width=160,height=120;
    constexpr double focal=600.0,yaw=0.18;
    const Image a=makeTexturedImage(width,height);
    const Mat3 h=rotationHomography(width,height,focal,yaw);
    const Image b=renderRotatedView(a,h);

    std::vector<PointCorrespondence> correspondences;
    for (int y=12; y<height-12; y+=12) {
        for (int x=12; x<width-12; x+=12) {
            const double z=h(2,0)*x+h(2,1)*y+h(2,2);
            if (std::abs(z)<1e-12) continue;
            const double ax=(h(0,0)*x+h(0,1)*y+h(0,2))/z;
            const double ay=(h(1,0)*x+h(1,1)*y+h(1,2))/z;
            if (ax>=0 && ay>=0 && ax<width && ay<height)
                correspondences.push_back({ax,ay,static_cast<double>(x),static_cast<double>(y)});
        }
    }
    std::vector<PointCorrespondence> model_validation;
    for (int y=18; y<height-18; y+=18) {
        for (int x=18; x<width-18; x+=18) {
            const double z=h(2,0)*x+h(2,1)*y+h(2,2);
            const double ax=(h(0,0)*x+h(0,1)*y+h(0,2))/z;
            const double ay=(h(1,0)*x+h(1,1)*y+h(1,2))/z;
            if (ax>=0 && ay>=0 && ax<width && ay<height)
                model_validation.push_back({ax,ay,static_cast<double>(x),static_cast<double>(y)});
        }
    }
    bool spherical=false;
    double estimated_focal=0.0;
    double fit_rmse=0.0;
    CameraFitDiagnostics camera_diagnostics;
    GeometryModelDiagnostics model_diagnostics;
    const Image panorama=warpAndBlend(a,b,h,correspondences,&spherical,&estimated_focal,&fit_rmse,
                                      &camera_diagnostics,model_validation,&model_diagnostics);
    if (panorama.empty() || spherical || camera_diagnostics.status != "accepted" ||
        !camera_diagnostics.lm_converged) {
        std::cerr << "A valid spherical-camera candidate exists, but the conservative selection rule must retain Homography; status="
                  << camera_diagnostics.status << ", reason=" << camera_diagnostics.rejection_reason
                  << ", selected=" << model_diagnostics.selected_model
                  << ", decision=" << model_diagnostics.decision << "\n";
        return 1;
    }
    if (model_diagnostics.selected_model != "global_homography" ||
        !model_diagnostics.homography_candidate_valid ||
        !model_diagnostics.spherical_candidate_valid ||
        model_diagnostics.selected_validation_points < 8 ||
        model_diagnostics.spherical_score_gain >= model_diagnostics.spherical_required_score_gain) {
        std::cerr << "For an equivalent pure-rotation model, the simpler Homography must be preferred; selected model="
                  << model_diagnostics.selected_model << ", decision=" << model_diagnostics.decision
                  << ", H score=" << model_diagnostics.homography_score
                  << ", S score=" << model_diagnostics.spherical_score
                  << ", gain=" << model_diagnostics.spherical_score_gain
                  << ", required=" << model_diagnostics.spherical_required_score_gain << "\n";
        return 5;
    }

    if (std::abs(camera_diagnostics.candidate_focal_px-focal)/focal>0.08) {
        std::cerr << "The spherical-camera candidate focal length is outside the allowed interval: "
                  << camera_diagnostics.candidate_focal_px << " vs " << focal << "\n";
        return 2;
    }

    constexpr int large_width=640, large_height=480;
    constexpr double large_focal=2400.0;
    const Image large_a=makeTexturedImage(large_width,large_height);
    const Mat3 large_h=rotationHomography(large_width,large_height,large_focal,yaw);
    const Image large_b=renderRotatedView(large_a,large_h);
    std::vector<PointCorrespondence> large_correspondences;
    for(int y=48;y<large_height-48;y+=48){
        for(int x=48;x<large_width-48;x+=48){
            const double z=large_h(2,0)*x+large_h(2,1)*y+large_h(2,2);
            if(std::abs(z)<1e-12)continue;
            const double ax=(large_h(0,0)*x+large_h(0,1)*y+large_h(0,2))/z;
            const double ay=(large_h(1,0)*x+large_h(1,1)*y+large_h(1,2))/z;
            if(ax>=0&&ay>=0&&ax<large_width&&ay<large_height)
                large_correspondences.push_back({ax,ay,static_cast<double>(x),static_cast<double>(y)});
        }
    }
    bool large_spherical=false;
    double large_estimated_focal=0.0;
    double large_fit_rmse=0.0;
    CameraFitDiagnostics large_camera_diagnostics;
    GeometryModelDiagnostics large_model_diagnostics;
    const Image large_panorama=warpAndBlend(large_a,large_b,large_h,
        large_correspondences,&large_spherical,&large_estimated_focal,&large_fit_rmse,
        &large_camera_diagnostics,{},&large_model_diagnostics);
    if(large_panorama.empty() || large_camera_diagnostics.status != "accepted" ||
       !large_camera_diagnostics.lm_converged ||
       std::abs(large_camera_diagnostics.candidate_focal_px-large_focal)/large_focal>0.08 ||
       (large_spherical && std::abs(large_estimated_focal-large_focal)/large_focal>0.08) ||
       (!large_spherical && large_model_diagnostics.selected_model != "global_homography")){
        std::cerr << "Scale-invariance test failed at 640x480: spherical camera="
                  << large_spherical << ", candidate focal=" << large_camera_diagnostics.candidate_focal_px
                  << ", selected focal=" << large_estimated_focal
                  << ", expected=" << large_focal << "\n";
        return 4;
    }

    bool identity_spherical=true;
    double identity_focal=1.0;
    std::vector<PointCorrespondence> identity_validation;
    for (int y=10; y<height-10; y+=10)
        for (int x=10; x<width-10; x+=10)
            identity_validation.push_back({static_cast<double>(x),static_cast<double>(y),
                                           static_cast<double>(x),static_cast<double>(y)});
    GeometryModelDiagnostics identity_model_diagnostics;
    WarpDiagnostics identity_warp_diagnostics;
    const Image identity_panorama=warpAndBlend(a,a,Mat3{}, {},
        &identity_spherical,&identity_focal,nullptr,nullptr,
        identity_validation,&identity_model_diagnostics,1920,nullptr,
        &identity_warp_diagnostics);
    if (identity_panorama.empty() || identity_spherical || identity_focal!=0.0 ||
        identity_model_diagnostics.selected_model != "global_homography" ||
        !identity_model_diagnostics.homography_candidate_valid) {
        std::cerr << "The identity transform must select the validated fallback projection model\n";
        return 3;
    }

    const std::size_t identity_canvas_pixels =
        static_cast<std::size_t>(identity_warp_diagnostics.canvas_width) *
        identity_warp_diagnostics.canvas_height;
    if (identity_warp_diagnostics.warped_a.empty() ||
        identity_warp_diagnostics.warped_b.empty() ||
        identity_warp_diagnostics.panorama_before_crop.empty() ||
        identity_warp_diagnostics.valid_a.size() != identity_canvas_pixels ||
        identity_warp_diagnostics.valid_b.size() != identity_canvas_pixels ||
        identity_warp_diagnostics.overlap_mask.size() != identity_canvas_pixels ||
        identity_warp_diagnostics.source_ownership.size() != identity_canvas_pixels ||
        identity_warp_diagnostics.seam_mask.size() != identity_canvas_pixels ||
        identity_warp_diagnostics.seam_x_by_row.size() !=
            static_cast<std::size_t>(identity_warp_diagnostics.canvas_height)) {
        std::cerr << "Post-warp source-ownership diagnostic buffers do not match the output-canvas dimensions\n";
        return 9;
    }
    std::size_t identity_overlap_pixels = 0;
    std::size_t identity_selected_left = 0;
    std::size_t identity_selected_right = 0;
    for (std::size_t i = 0; i < identity_canvas_pixels; ++i) {
        identity_overlap_pixels += identity_warp_diagnostics.overlap_mask[i] != 0 ? 1u : 0u;
        identity_selected_left += identity_warp_diagnostics.source_ownership[i] == 1 ? 1u : 0u;
        identity_selected_right += identity_warp_diagnostics.source_ownership[i] == 2 ? 1u : 0u;
    }
    if (identity_overlap_pixels == 0 || identity_selected_left == 0 ||
        identity_selected_right == 0) {
        std::cerr << "Warp diagnostics did not record both source images and the overlap region\n";
        return 10;
    }

    Image edge_a = makeTexturedImage(width, height);
    Image edge_b = makeTexturedImage(width, height);
    for (int y = 0; y < height; ++y) {
        auto* a_right = edge_a.pixel(width - 1, y);
        a_right[0] = 245; a_right[1] = 20; a_right[2] = 30;
        auto* b_left = edge_b.pixel(0, y);
        b_left[0] = 20; b_left[1] = 235; b_left[2] = 35;
    }
    Mat3 staggered_translation;
    staggered_translation.v = {1,0,-30, 0,1,20, 0,0,1};
    PanoramaCropDiagnostics crop_diagnostics;
    const Image full_content_panorama = warpAndBlend(
        edge_a, edge_b, staggered_translation, {}, nullptr, nullptr, nullptr,
        nullptr, {}, nullptr, 1920, &crop_diagnostics);
    if (full_content_panorama.empty() ||
        full_content_panorama.width != width + 30 ||
        full_content_panorama.height != height + 20) {
        std::cerr << "Content-preserving crop returned an unexpected size: "
                  << full_content_panorama.width << "x" << full_content_panorama.height
                  << "; expected " << (width + 30) << "x" << (height + 20) << "\n";
        return 6;
    }
    const auto* retained_left = full_content_panorama.pixel(0, 60);
    const auto* retained_right = full_content_panorama.pixel(full_content_panorama.width - 1, 60);
    if (retained_left[0] > 100 || retained_left[1] < 160 || retained_left[2] > 100 ||
        retained_right[0] < 180 || retained_right[1] > 100 || retained_right[2] > 100) {
        std::cerr << "Panorama cropping removed or changed a border pixel that belongs to only one source image; "
                  << "left=" << static_cast<int>(retained_left[0]) << ","
                  << static_cast<int>(retained_left[1]) << ","
                  << static_cast<int>(retained_left[2]) << "; right="
                  << static_cast<int>(retained_right[0]) << ","
                  << static_cast<int>(retained_right[1]) << ","
                  << static_cast<int>(retained_right[2]) << "; crop region="
                  << crop_diagnostics.crop_x << "," << crop_diagnostics.crop_y << ","
                  << crop_diagnostics.crop_width << "," << crop_diagnostics.crop_height << "\n";
        return 7;
    }
    if (crop_diagnostics.policy != "preserve_all_valid_content" ||
        crop_diagnostics.crop_x < 0 || crop_diagnostics.crop_y < 0 ||
        crop_diagnostics.valid_pixels_before_crop == 0 ||
        crop_diagnostics.valid_pixels_retained != crop_diagnostics.valid_pixels_before_crop ||
        std::abs(crop_diagnostics.valid_pixel_retention_ratio - 1.0) > 1e-12) {
        std::cerr << "Crop diagnostics did not confirm that all valid pixels were retained\n";
        return 8;
    }

    std::cout << "PASS: pure-rotation spherical-camera candidate, focal length=" << camera_diagnostics.candidate_focal_px
              << " px; Global Homography was retained by the model-selection criteria; "
              << "cropping preserved both border markers and 100% of valid pixels\n";
    return 0;
}
