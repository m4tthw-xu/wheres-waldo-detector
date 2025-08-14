# Waldo Detection

Detect “Waldo” in large images using a fine-tuned **Faster R-CNN (ResNet50-FPN)** model in **PyTorch**.  
The workflow is split into two notebooks:

- `waldo_model_builder.ipynb` — dataset construction, dataloaders, model setup, and training
- `waldo_detection_tester.ipynb` — sliding-window inference, post-processing, and visualization

## Project Overview

### Data & Annotations
- **Positive samples**: images with Waldo annotated as **polygon(s)** in LabelMe-style JSON (`annotation['shapes']` with `label == 'waldo'` and `points`).
- **Negative samples**: a “notwaldo” folder of backgrounds/decoys.
- Custom `WaldoDataset` parses JSON polygons into bounding boxes; `NotWaldoDataset` provides empty labels.
- Class balancing via random sampling of negatives and `ConcatDataset` to form a combined dataset.

### Model
- **Backbone**: `torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)`
- **Head**: ROI head replaced with `FastRCNNPredictor(in_features, num_classes=2)`
- **Optimizer & LR**: `SGD(lr=0.005, momentum=0.9, weight_decay=5e-4)` + `StepLR(step_size=3, gamma=0.1)`
- Training loop uses the detector’s built-in multi-task loss on batches from a `DataLoader` with a custom `collate_fn`.

### Training Flow (`waldo_model_builder.ipynb`)
1. Build datasets (`WaldoDataset`, `NotWaldoDataset`) and balance positives vs. negatives.
2. Split into train/test subsets; create dataloaders.
3. Initialize Faster R-CNN, swap the box predictor for 2 classes.
4. Train for N epochs, stepping the LR scheduler and logging epoch loss.
5. Optionally save/load model weights (`.pth`).

### Inference & Post-processing (`waldo_detection_tester.ipynb`)
- **Sliding window** over large images (e.g., window=256, stride=128) to keep inference memory-friendly.
- For each crop:
  - Normalize and run a forward pass.
  - Collect boxes/scores/labels above a **confidence threshold**.
- **Aggregation**:
  - Custom IoU-based consolidation groups overlapping detections and **averages box coordinates** and scores (a simplified, tunable alternative to NMS).
- **Visualization**:
  - Draw predicted boxes on the full image.
  - Generate a **confidence heatmap** by accumulating scores in detected regions for quick qualitative assessment.
  - Helpful utilities: `visualize_detections`, `create_confidence_heatmap`, `visualize_heatmap`, etc.

## Key Technical Highlights
- **PyTorch** + **torchvision detection API** for end-to-end object detection.
- **LabelMe JSON polygon → bounding box** conversion inside a custom `Dataset`.
- **Class balancing** via random negative sampling and `ConcatDataset`.
- **Sliding-window inference** for high-res images without resizing them destructively.
- **IoU-based box aggregation** (mean box + mean score) to merge window-level detections.
- **Confidence heatmaps** for intuitive, visual QA.
- **Reproducible dataloading patterns** (custom `collate_fn`, transforms).

## File Structure
```
.
├─ waldo_model_builder.ipynb      # Build datasets, train Faster R-CNN, save weights
├─ waldo_detection_tester.ipynb   # Load weights, sliding-window inference, visualize & heatmap
└─ data/
   ├─ waldo/                      # Waldo images
   ├─ notwaldo/                   # Negative/background images
   └─ annotations/                # LabelMe-style JSON (polygons for 'waldo')
```

## Getting Started

### Dependencies
- Python, PyTorch, torchvision, NumPy, PIL, Matplotlib

```bash
pip install torch torchvision numpy pillow matplotlib
```

### Train
1. Place data into `data/waldo`, `data/notwaldo`, and `data/annotations` (LabelMe JSON).
2. Open `waldo_model_builder.ipynb`:
   - Adjust paths for your environment.
   - Run cells to construct datasets, train, and save weights (e.g., `waldo_detector_x-y_weights.pth`).

### Test / Demo
1. Open `waldo_detection_tester.ipynb`.
2. Set the path to your saved weights and the test image.
3. Tune `window_size`, `stride`, and `confidence_threshold`.
4. Run sliding-window inference, render **detections** and the **confidence heatmap**.

## Notes & Tips
- If detections are sparse, try **lowering** the confidence threshold or **reducing** the stride.
- Increase stride for speed; decrease for finer localization.
- The IoU threshold in aggregation controls how aggressively overlapping boxes are merged.

