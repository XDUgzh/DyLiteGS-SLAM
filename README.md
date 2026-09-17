# DyLiteGS-SLAM

**Hierarchical Temporal State Recognition and Selective Updating for Dynamic RGB-D Mapping**

DyLiteGS-SLAM is a Gaussian-splatting-based RGB-D SLAM framework for dynamic scenes. It aims to reduce mapping computation while maintaining tracking accuracy and rendering quality by coordinating object lifecycle management with selective local updates.

- **Object lifecycle management** retains object identities and maps through occlusion and re-entry.
- **Continuous-time update selection** uses observation history and elapsed time to choose Reuse, Geometry, or Full updates for local Gaussian regions.
- **Counterfactual supervision** learns to select low-cost updates using a Full-update quality reference.

## Code release

The code will be released in this repository upon formal acceptance of the paper.
