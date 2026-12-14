# References

The references below identify the algorithmic foundations relevant to this project. The exact methods, formulas, parameters, and processing steps used by the implementation are defined by the submitted source code in `src/` and `include/stitch/`. The implementation should not be assumed to reproduce every detail of the referenced publications.

1. C. Harris and M. Stephens, “A Combined Corner and Edge Detector,” Alvey Vision Conference, 1988. Reference for the Harris corner response used in the feature detection stage.

2. D. G. Lowe, “Distinctive Image Features from Scale-Invariant Keypoints,” *International Journal of Computer Vision*, vol. 60, pp. 91–110, 2004. Reference for SIFT-style local gradient descriptors. The project uses multi-scale Harris feature detection and a 128-dimensional gradient-histogram descriptor with RootSIFT normalization. It does not implement the standard Difference-of-Gaussians SIFT detector.

3. R. Arandjelović and A. Zisserman, “Three Things Everyone Should Know to Improve Object Retrieval,” *Proceedings of CVPR*, 2012, pp. 2911–2918. Reference for RootSIFT descriptor normalization.

4. M. A. Fischler and R. C. Bolles, “Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography,” *Communications of the ACM*, vol. 24, no. 6, pp. 381–395, 1981. Reference for RANSAC-based robust model estimation.

5. R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004. Reference for coordinate normalization, Direct Linear Transformation (DLT), Homography estimation, and two-view geometry.

6. R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Springer, 2022. General reference for image alignment, camera models, image warping, and panorama stitching.

7. P. J. Burt and E. H. Adelson, “A Multiresolution Spline with Application to Image Mosaics,” *ACM Transactions on Graphics*, vol. 2, no. 4, pp. 217–236, 1983. Reference for multi-resolution image blending.

8. M. Brown and D. G. Lowe, “Automatic Panoramic Image Stitching using Invariant Features,” *International Journal of Computer Vision*, vol. 74, pp. 59–73, 2007. Reference for feature-based automatic panorama stitching.

## Implementation Documentation

The submitted source code is the authoritative description of the implementation evaluated in this project.

- `src/` contains the implementation source files.
- `include/stitch/` contains the project headers and configuration definitions.

The algorithm descriptions and parameter values in the report must be consistent with these submitted files.

## AI Assistance Declaration

ChatGPT was used to assist with reviewing the assignment requirements, reading and explaining source code, identifying inconsistencies, debugging support, and preparing parts of the experiment notebook and report.

The team is responsible for reviewing and verifying all generated or modified content, understanding the submitted implementation, checking the experimental results, and being able to explain the project during the oral defense.