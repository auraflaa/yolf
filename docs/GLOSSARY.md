# YOLF Terminology & Glossary

| Term | Definition |
|---|---|
| **Base Pass** | A single full-image forward pass evaluated at the detector's native input resolution ($640\times 640$). Discovers large objects and proposes low-confidence candidate priors. |
| **Coverage Grid** | A layer of non-overlapping $640\text{ px}$ tiles covering the entire high-resolution image to resolve objects at native pixel density. |
| **Uncertainty Windows** | High-resolution ($320\text{ px}$) crops dynamically centered on clusters of low-confidence, small candidate detections, achieving $2\times$ optical magnification. |
| **Centrality Score ($C$)** | A continuous scalar in $[0, 1]$ measuring how close a detected box is to the centroid of its originating tile or window. Boxes near the center receive higher centrality. |
| **Centrality NMS** | Greedy non-maximum suppression where bounding boxes are ranked by $\text{score} \cdot ((1 - w) + w \cdot C)$ rather than raw confidence alone. |
| **Base Trust Gating** | A mechanism where base-pass detections exceeding $160\text{ px}$ (`base_trust_px`) receive full centrality ($C=1.1$), guaranteeing that whole objects are never suppressed by zoom fragments. |
| **Grid Edge Drop** | A YOLF-v3 filter that suppresses detections touching an interior grid tile border while preserving detections on the true outer image boundary. |
| **Fragment Containment** | A YOLF-v3 post-fusion filter that suppresses sub-detections lying $\ge 80\%$ inside a trusted base detection of the same class. |
| **Effective Radius ($R_{\text{eff}}$)** | In YOLF-S, a density-scaled boundary circle evaluated per tile. Detections outside $R_{\text{eff}}$ trigger targeted dynamic refinement crops. |
