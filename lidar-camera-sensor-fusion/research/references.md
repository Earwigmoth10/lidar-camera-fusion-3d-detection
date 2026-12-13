# References

> **Verification status.** The sandbox that produced this repository had **no internet access**, so titles, authors, years and
> venues below are from memory of well-known papers and were **NOT checked against the publishers**. No DOIs are listed on
> purpose (an unchecked DOI would risk being invented). arXiv identifiers are given as the stable link where I am confident of
> them. **Before submitting anything, open each link and confirm title/authors/venue/year**, and add DOIs from the publisher page.

## Datasets
1. A. Geiger, P. Lenz, R. Urtasun. *Are we ready for autonomous driving? The KITTI vision benchmark suite.* CVPR 2012. Data/site: https://www.cvlibs.net/datasets/kitti/
2. A. Geiger, P. Lenz, C. Stiller, R. Urtasun. *Vision meets robotics: The KITTI dataset.* International Journal of Robotics Research, 2013.
3. H. Caesar et al. *nuScenes: A multimodal dataset for autonomous driving.* CVPR 2020. arXiv:1903.11027. https://www.nuscenes.org/
4. X. Chen et al. *3D Object Proposals for Accurate Object Class Detection.* NeurIPS 2015 (origin of the common KITTI 3712/3769 train/val split).

## Point-cloud and 3D detection
5. C. R. Qi, H. Su, K. Mo, L. J. Guibas. *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation.* CVPR 2017. arXiv:1612.00593
6. Y. Zhou, O. Tuzel. *VoxelNet: End-to-End Learning for Point Cloud Based 3D Object Detection.* CVPR 2018. arXiv:1711.06396
7. A. H. Lang et al. *PointPillars: Fast Encoders for Object Detection from Point Clouds.* CVPR 2019. arXiv:1812.05784
8. X. Zhou, D. Wang, P. Krahenbuhl. *Objects as Points.* arXiv:1904.07850, 2019.
9. T. Yin, X. Zhou, P. Krahenbuhl. *Center-based 3D Object Detection and Tracking.* CVPR 2021. arXiv:2006.11275
10. T.-Y. Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017. arXiv:1708.02002

## Camera and monocular 3D
11. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016. arXiv:1512.03385
12. T. Roddick, A. Kendall, R. Cipolla. *Orthographic Feature Transform for Monocular 3D Object Detection.* BMVC 2019. arXiv:1811.08188
13. J. Philion, S. Fidler. *Lift, Splat, Shoot: Encoding Images from Arbitrary Camera Rigs by Implicitly Unprojecting to 3D.* ECCV 2020. arXiv:2008.05711

## Multimodal fusion
14. X. Chen, H. Ma, J. Wan, B. Li, T. Xia. *Multi-View 3D Object Detection Network for Autonomous Driving (MV3D).* CVPR 2017. arXiv:1611.07759
15. M. Liang, B. Yang, S. Wang, R. Urtasun. *Deep Continuous Fusion for Multi-Sensor 3D Object Detection.* ECCV 2018.
16. T. Liang et al. *BEVFusion: A Simple and Robust LiDAR-Camera Fusion Framework.* NeurIPS 2022. arXiv:2205.13790
17. Z. Liu et al. *BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation.* ICRA 2023. arXiv:2205.13542
18. A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017. arXiv:1706.03762

## Software
19. A. Paszke et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019. https://pytorch.org/
20. torchvision documentation (model weights, licences): https://pytorch.org/vision/stable/models.html

*This project's models are original compact implementations inspired by refs 5, 7, 8, 9, 12; they are not reproductions of those
methods and make no claim of matching their reported accuracy.*
