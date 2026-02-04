from PIL import Image
import numpy as np
import os

class ImageAnalyzer:
    """Analyzes images to extract CMYK values and whitespace ratio"""
    
    def __init__(self):
        pass
    
    def analyze_image(self, image_path):
        """
        Analyze an image file and extract CMYK values and whitespace ratio
        
        Args:
            image_path: Path to the image file
            
        Returns:
            dict: {
                'cyan': float,
                'magenta': float,
                'yellow': float,
                'black': float,
                'coverage': float,
                'whitespace': float,
                'success': bool,
                'error': str (if failed)
            }
        """
        try:
            if not os.path.exists(image_path):
                return {
                    'success': False,
                    'error': 'File not found'
                }
            
            # Open image
            img = Image.open(image_path)
            
            # Convert to RGB if not already
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Convert to numpy array for faster processing
            img_array = np.array(img)
            
            # Convert RGB to CMYK
            cmyk_values = self._rgb_to_cmyk(img_array)
            
            # Calculate whitespace (assuming white/near-white pixels)
            whitespace_ratio = self._calculate_whitespace(img_array)
            coverage_ratio = 100 - whitespace_ratio
            
            return {
                'cyan': round(float(cmyk_values['c']), 2),
                'magenta': round(float(cmyk_values['m']), 2),
                'yellow': round(float(cmyk_values['y']), 2),
                'black': round(float(cmyk_values['k']), 2),
                'coverage': round(float(coverage_ratio), 2),
                'whitespace': round(float(whitespace_ratio), 2),
                'success': True
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _rgb_to_cmyk(self, img_array):
        """
        Convert RGB image array to CMYK percentages
        FIXED: Properly handles k=1 (pure black) to avoid NaN from divide by zero
        """
        # Normalize RGB values to 0-1 range
        r = img_array[:, :, 0] / 255.0
        g = img_array[:, :, 1] / 255.0
        b = img_array[:, :, 2] / 255.0
        
        # Calculate K (black)
        k = 1 - np.maximum(np.maximum(r, g), b)
        
        # FIXED: Where k == 1 (pure black pixel), set CMY to 0 directly
        # Where k != 1, calculate normally
        # np.where(condition, value_if_true, value_if_false)
        denom = 1 - k  # This is 0 when k=1, but we won't use it there
        
        c = np.where(k == 1, 0.0, (1 - r - k) / np.where(k == 1, 1, denom))
        m = np.where(k == 1, 0.0, (1 - g - k) / np.where(k == 1, 1, denom))
        y = np.where(k == 1, 0.0, (1 - b - k) / np.where(k == 1, 1, denom))
        
        # Calculate average percentages
        return {
            'c': float(np.nanmean(c) * 100),
            'm': float(np.nanmean(m) * 100),
            'y': float(np.nanmean(y) * 100),
            'k': float(np.nanmean(k) * 100)
        }
    
    def _calculate_whitespace(self, img_array, threshold=240):
        """
        Calculate whitespace ratio in the image
        
        Args:
            img_array: numpy array of RGB values
            threshold: RGB value above which a pixel is considered "white"
            
        Returns:
            float: Percentage of whitespace
        """
        # Check if pixels are close to white (all RGB values > threshold)
        white_mask = np.all(img_array >= threshold, axis=2)
        
        # Calculate ratio
        white_pixels = np.sum(white_mask)
        total_pixels = img_array.shape[0] * img_array.shape[1]
        
        whitespace_ratio = (white_pixels / total_pixels) * 100
        
        return whitespace_ratio
    
    def batch_analyze(self, image_paths):
        """
        Analyze multiple images at once
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            dict: Results keyed by file path
        """
        results = {}
        for path in image_paths:
            results[path] = self.analyze_image(path)
        return results