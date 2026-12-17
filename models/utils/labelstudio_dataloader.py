"""
Polygon training dataset: Label Studio annotations exported to S3 storage.
"""

import os
import cv2
import numpy as np
import json
from torch.utils.data import Dataset
from PIL import Image, ImageDraw


class LabelStudioS3DatasetNumeric(Dataset):
    """
    S3-based dataset for Label Studio annotations with numeric file names
    """
    
    def __init__(self, bucket_name, img_prefix="images/", annotation_prefix="annotations/", 
                 transform=None, multilabel=False, class_names=None):
        """
        Initialize S3-based dataset
        
        Args:
            bucket_name: S3 bucket name
            img_prefix: Prefix for images in the bucket
            annotation_prefix: Prefix for annotations in the bucket
            transform: Albumentations transform
            multilabel: Whether to use multilabel format
            class_names: List of class names (Background first)
        """
        self.bucket_name = bucket_name
        self.img_prefix = img_prefix
        self.annotation_prefix = annotation_prefix
        self.transform = transform
        self.multilabel = multilabel
        self.class_names = class_names or ["Background"]
        
        from models.utils.s3_client import get_s3_client
        self.s3_client = get_s3_client()
        
        # Load image-annotation pairs
        self.image_annotation_pairs = self._load_image_annotation_pairs()
        
        if len(self.image_annotation_pairs) == 0:
            raise ValueError(f"No image-annotation pairs found in bucket {bucket_name}")
        
        print(f"✅ Loaded {len(self.image_annotation_pairs)} image-annotation pairs")
    
    def _load_image_annotation_pairs(self):
        """Load image-annotation pairs from S3 storage"""
        pairs = []
        
        try:
            # Get all annotation files (paginated, so >1000 annotations are not truncated)
            from models.utils.s3_client import iter_objects
            objects = list(iter_objects(self.s3_client, self.bucket_name, self.annotation_prefix))
            
            if not objects:
                print(f"No annotations found in {self.annotation_prefix}")
                return pairs
            
            for obj in objects:
                # Skip directory placeholders and only accept actual files
                if obj['Key'].endswith('/') or obj['Size'] == 0:
                    continue
                
                # Accept files without extensions (Label Studio format)
                if not '.' in obj['Key'].split('/')[-1]:
                    annotation_key = obj['Key']
                    
                    # Load annotation to get image path
                    annotation_data = self._load_annotation_from_s3(annotation_key)
                    if annotation_data and 'task' in annotation_data:
                        task_data = annotation_data['task'].get('data', {})
                        image_path = task_data.get('image', '')
                        
                        # Extract image key from S3 URL
                        if image_path.startswith('s3://'):
                            # Remove s3://bucket_name/ prefix
                            image_key = image_path.replace(f's3://{self.bucket_name}/', '')
                            
                            # Check if image exists
                            try:
                                self.s3_client.head_object(Bucket=self.bucket_name, Key=image_key)
                                pairs.append((image_key, annotation_key))
                            except:
                                print(f"⚠️ Image not found: {image_key}")
                                continue
            
            return pairs
            
        except Exception as e:
            print(f"Error loading image-annotation pairs: {e}")
            return pairs
    
    def _load_image_from_s3(self, image_key):
        """Load image from S3 storage"""
        try:
            import cv2
            import numpy as np
            
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=image_key)
            image_data = response['Body'].read()
            
            # Convert to numpy array
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                print(f"Could not decode image: {image_key}")
                return None
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image
            
        except Exception as e:
            print(f"Error loading image {image_key}: {e}")
            return None
    
    def _load_annotation_from_s3(self, annotation_key):
        """Load annotation JSON from S3 storage"""
        try:
            import json
            
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=annotation_key)
            annotation_data = response['Body'].read().decode('utf-8')
            return json.loads(annotation_data)
            
        except Exception as e:
            print(f"Error loading annotation {annotation_key}: {e}")
            return None
    
    def _parse_labelstudio_annotation(self, annotation_data):
        """Parse Label Studio annotation and create mask"""
        try:
            import cv2
            import numpy as np
            
            if not annotation_data or 'result' not in annotation_data:
                return None
            
            # Get image dimensions from annotation
            result = annotation_data['result']
            if not result:
                return None
            
            # Get dimensions from first result
            first_result = result[0]
            original_width = first_result.get('original_width', 512)
            original_height = first_result.get('original_height', 512)
            
            # Create empty mask
            mask = np.zeros((original_height, original_width), dtype=np.uint8)
            
            # Process each annotation result
            for item in result:
                if item.get('type') == 'polygonlabels':
                    value = item.get('value', {})
                    points = value.get('points', [])
                    labels = value.get('polygonlabels', [])
                    
                    if points and labels:
                        # Convert points to polygon format
                        polygon_points = [(int(p[0] * original_width / 100), int(p[1] * original_height / 100)) for p in points]
                        
                        # Create mask for this polygon
                        polygon_mask = self._polygon_to_mask(polygon_points, original_height, original_width)
                        
                        # Get class ID
                        class_label = labels[0]
                        class_id = self.class_names.index(class_label) if class_label in self.class_names else 1
                        
                        # Add to main mask
                        mask = np.maximum(mask, polygon_mask * class_id)
            
            return mask
            
        except Exception as e:
            print(f"Error parsing annotation: {e}")
            return None
    
    def _polygon_to_mask(self, polygon_points, height, width):
        """Convert polygon points to binary mask"""
        try:
            from PIL import Image, ImageDraw
            
            # Create a PIL image for drawing
            img = Image.new('L', (width, height), 0)
            draw = ImageDraw.Draw(img)
            
            # Draw the polygon
            if len(polygon_points) >= 3:  # Need at least 3 points for a polygon
                draw.polygon(polygon_points, fill=1)
            
            # Convert to numpy array
            mask = np.array(img)
            return mask
            
        except Exception as e:
            print(f"Error converting polygon to mask: {e}")
            return np.zeros((height, width), dtype=np.uint8)
    
    def __len__(self):
        return len(self.image_annotation_pairs)
    
    def __getitem__(self, idx):
        img_key, annotation_key = self.image_annotation_pairs[idx]
        
        # Load image from S3 storage
        image = self._load_image_from_s3(img_key)
        if image is None:
            raise ValueError(f"Could not load image: {img_key}")
        
        # Load and parse annotation from S3 storage
        annotation_data = self._load_annotation_from_s3(annotation_key)
        mask = self._parse_labelstudio_annotation(annotation_data)
        if mask is None:
            # Create empty mask at target size if no annotation
            mask = np.zeros((512, 512), dtype=np.uint8)
        
        # Resize image to match mask dimensions (512x512) - ensure consistency
        image = cv2.resize(image, (512, 512))
        
        # Convert to multilabel format if needed
        if self.multilabel:
            h, w = mask.shape
            num_classes = len(self.class_names)
            multilabel_mask = np.zeros((num_classes, h, w), dtype=np.float32)
            
            # Create binary masks for each class
            for i, class_name in enumerate(self.class_names):
                if i == 0:  # Background class
                    multilabel_mask[i] = (mask == 0).astype(np.float32)
                else:  # Object classes
                    multilabel_mask[i] = (mask == i).astype(np.float32)
            
            mask = multilabel_mask.transpose(1, 2, 0)  # (H, W, C) for albumentations
        
        # Apply transforms
        if self.transform:
            try:
                augmented = self.transform(image=image, mask=mask)
                image = augmented["image"]
                
                if self.multilabel:
                    mask = augmented["mask"].permute(2, 0, 1)  # (C, H, W) for PyTorch
                else:
                    mask = augmented["mask"].unsqueeze(0)  # (1, H, W)
            except Exception as e:
                print(f"❌ Transform error: {e}")
                print(f"❌ Image shape: {image.shape}, Mask shape: {mask.shape}")
                raise e
        
        return image, mask 