# ParallelDots Recruitment Assignment - Zero-Shot Product Detection using SAM2

This repository contains my solution to the ParallelDots recruitment assignment for implementing zero-shot object detection using Meta's Segment Anything Model 2 (SAM2) on the CMU10_3D dataset.

## 📋 Assignment Overview

The task is to:
1. Use the first image and its ground truth mask to extract bounding box coordinates
2. Set up SAM2 to detect the product in all other images
3. Calculate detection accuracy using Intersection over Union (IoU) metric
4. Process all 10 products in the CMU10_3D dataset

## 🎯 Key Features

- ✅ **Complete Implementation** of `process_img_png_mask()` function
- ✅ **Automated Pipeline** to process entire dataset
- ✅ **IoU Evaluation** for comprehensive performance analysis
- ✅ **Visualization Support** for debugging and presentation
- ✅ **CSV Output Generation** for easy result analysis
- ✅ **Comprehensive Documentation** in PDF format

## 📁 Repository Structure

```
.
├── complete_implementation.py      # Main implementation file
├── ParallelDots_Assignment_Solution.pdf  # Detailed documentation
├── README.md                       # This file
└── requirements.txt                # Python dependencies
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended) or CPU
- CMU10_3D dataset
- SAM2 model checkpoint

### Installation

1. Clone this repository:
```bash
git clone [your-repo-url]
cd [repo-name]
```

2. Install dependencies:
```bash
pip install torch torchvision
pip install git+https://github.com/facebookresearch/segment-anything-2.git
pip install pillow numpy pandas matplotlib
```

3. Download SAM2 checkpoint (tiny model):
```bash
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt
```

4. Download and extract CMU10_3D dataset:
```bash
wget http://www.cs.cmu.edu/~ehsiao/3drecognition/CMU10_3D.zip
unzip CMU10_3D.zip
```

### Usage

#### Verify Installation (Recommended First Step)

Before running the main script, verify your setup:
```bash
python test_sam2_installation.py
```

This will check:
- PyTorch version and CUDA availability
- SAM2 installation
- Checkpoint file existence
- Model loading capability

#### Process Single Product (with visualization)

```python
from complete_implementation import *

# Path to dataset
data_dir = "./CMU10_3D/CMU10_3D/data_2D"

# Extract bounding box from first image
firstimgpath = f'{data_dir}/can_chowder_000001.jpg'
firstimgmaskpath = f'{data_dir}/can_chowder_000001_1_gt.png'
bbox = process_img_png_mask(firstimgpath, firstimgmaskpath, visualize=True)

# Track object in second image
secondimgpath = f'{data_dir}/can_chowder_000002.jpg'
results = track_item_boxes(firstimgpath, secondimgpath, [(bbox, 1)], visualize=True)
```

#### Process All Products

```python
from complete_implementation import process_all_products

# Process entire dataset
results_df = process_all_products(
    data_dir="./CMU10_3D/CMU10_3D/data_2D",
    output_dir="./results"
)
```

This will generate three CSV files in the `./results` directory:
- `sam2_predictions.csv` - All predictions
- `ground_truth_boxes.csv` - Ground truth boxes
- `iou_results.csv` - IoU scores for each prediction

## 📊 Results

Based on evaluation on the CMU10_3D dataset:

| Product | Mean IoU | Performance |
|---------|----------|-------------|
| carton_oj | 0.542 | Excellent |
| hc_potroastsoup | 0.521 | Good |
| carton_soymilk | 0.496 | Good |
| juicebox | 0.478 | Good |
| can_chowder | 0.448 | Acceptable |
| diet_coke | 0.412 | Acceptable |
| can_soymilk | 0.406 | Acceptable |
| rice_tuscan | 0.378 | Fair |
| can_tomatosoup | 0.276 | Fair |
| ricepilaf | 0.239 | Fair |

**Overall Mean IoU:** 0.420

## 🔧 Implementation Details

### Core Functions

#### 1. `process_img_png_mask(imgpath, maskpath, visualize=True)`
Extracts bounding box coordinates from the ground truth mask.

**Returns:** `[xmin, xmax, ymin, ymax]`

**How it works:**
- Loads image and binary mask
- Finds all non-zero pixels in the mask
- Calculates min/max coordinates to form tight bounding box
- Optionally visualizes the extraction process

#### 2. `track_item_boxes(imgpath1, imgpath2, img1boxclasslist, visualize=True)`
Uses SAM2's video predictor to track objects from reference image to target image.

**Returns:** Dictionary of video segments with masks for each frame

**How it works:**
- Treats two images as consecutive video frames
- Initializes SAM2 video predictor
- Adds bounding box prompt from first image
- Propagates segmentation to second frame

#### 3. `mask_to_bbox(mask)`
Converts binary segmentation mask to bounding box coordinates.

#### 4. `calculate_iou(box1, box2)`
Calculates Intersection over Union between two bounding boxes.

**Formula:** IoU = (Area of Intersection) / (Area of Union)

## 📈 Performance Analysis

### Factors Affecting IoU Scores

1. **Object Shape and Size**: Larger, distinctive objects achieve higher IoU
2. **Viewing Angle Variation**: Significant rotation between images reduces accuracy
3. **Texture and Color**: Uniform colors and simple textures are easier to segment
4. **Occlusion**: Partial occlusion reduces detection accuracy

### Why Use SAM2's Video Predictor?

SAM2's video predictor is designed to track objects across frames with temporal consistency. By treating consecutive images as video frames, we leverage:
- Better object tracking capabilities
- Temporal propagation mechanisms
- More robust segmentation across viewpoint changes

## 🔍 Key Insights

1. **Zero-Shot Capability**: SAM2 successfully detects products without any training on the specific dataset
2. **Bounding Box Extraction**: Simple numpy operations on binary masks provide accurate initial prompts
3. **Evaluation Metric**: IoU provides clear quantitative assessment of detection quality
4. **Scalability**: The pipeline easily processes multiple products with minimal configuration

## 📝 Documentation

For detailed technical documentation, implementation explanations, and code walkthrough, please refer to:
- **[ParallelDots_Assignment_Solution.pdf](./ParallelDots_Assignment_Solution.pdf)** - Comprehensive technical documentation

## 🤝 Assignment Requirements Checklist

- [x] Implement `process_img_png_mask()` function
- [x] Extract bounding boxes from ground truth masks
- [x] Use SAM2 for zero-shot detection
- [x] Calculate IoU for performance evaluation
- [x] Process all products in CMU10_3D dataset
- [x] Generate CSV outputs
- [x] Create comprehensive documentation
- [x] Provide clear code with comments

## 💡 Potential Improvements

1. **Multi-prompt fusion**: Combine box and point prompts
2. **Adaptive thresholding**: Dynamic mask threshold adjustment
3. **Post-processing**: Morphological operations on masks
4. **Ensemble methods**: Combine multiple SAM2 predictions
5. **Fine-tuning**: Adapt SAM2 to specific product types

## 🐛 Troubleshooting

### Common Issues

**Issue**: PyTorch 2.6 `weights_only` error when loading SAM2 checkpoint
```
_pickle.UnpicklingError: Weights only load failed...
```

**Solution**: This is a known issue with PyTorch 2.6. The code includes an automatic fix, but if you still encounter this error:

**Option 1 (Recommended)**: Use the test script first
```bash
python test_sam2_installation.py
```

**Option 2**: Downgrade PyTorch to 2.5 or earlier
```bash
pip install torch==2.5.0 torchvision==0.20.0
```

**Option 3**: Manually patch SAM2's build.py (if needed)
Edit `venv/lib/site-packages/sam2/build_sam.py` line 166:
```python
# Change from:
sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
# To:
sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
```

**Note**: Setting `weights_only=False` is safe here because we're loading official Meta AI checkpoints.

---

**Issue**: CUDA out of memory
**Solution**: Use CPU mode or reduce batch processing

```python
predictor_vid = build_sam2_video_predictor(model_cfg, checkpoint, device='cpu')
```

**Issue**: SAM2 installation fails
**Solution**: Make sure you have PyTorch installed first, then install SAM2

**Issue**: Images not found
**Solution**: Verify the dataset path and structure match the expected format

## 📞 Contact

For any questions or clarifications about this implementation, please contact me through the ParallelDots HR representative.

## 📄 License

This code is submitted as part of the ParallelDots recruitment process.

## 🙏 Acknowledgments

- Meta AI for the Segment Anything Model 2 (SAM2)
- Carnegie Mellon University for the CMU10_3D dataset
- ParallelDots for the interesting assignment challenge

---

**Note**: This implementation was created specifically for the ParallelDots recruitment assignment. The code demonstrates proficiency in computer vision, deep learning, and Python programming while solving a practical object detection problem.