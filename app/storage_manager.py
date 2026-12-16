import os
import io
from datetime import datetime
import uuid
from abc import ABC, abstractmethod

from models.utils.s3_client import get_s3_settings, get_s3_client, ensure_bucket, iter_objects

# Try to import streamlit, but don't fail if it's not available
try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False
    # Create a mock st object for non-streamlit environments
    class MockStreamlit:
        def success(self, msg): print(f"✅ {msg}")
        def error(self, msg): print(f"❌ {msg}")
        def warning(self, msg): print(f"⚠️ {msg}")
        def info(self, msg): print(f"ℹ️ {msg}")
    st = MockStreamlit()


def _report(kind, msg):
    """Show a message in Streamlit when available, otherwise print it."""
    if STREAMLIT_AVAILABLE:
        getattr(st, kind)(msg)
    else:
        print(msg)


IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tif', '.tiff')


class StorageProvider(ABC):
    """Abstract base class for storage providers"""

    @abstractmethod
    def upload_image(self, file_data, filename=None):
        """Upload an image file to storage"""
        pass

    @abstractmethod
    def list_images(self, prefix="images/"):
        """List all images in storage"""
        pass

    @abstractmethod
    def download_image(self, blob_name):
        """Download an image from storage"""
        pass

    @abstractmethod
    def delete_image(self, blob_name):
        """Delete an image from storage"""
        pass

    @abstractmethod
    def get_image_url(self, blob_name):
        """Get the URL of an image"""
        pass


class S3Provider(StorageProvider):
    """S3-compatible storage provider (configured via S3_* environment variables)"""

    def __init__(self, bucket_name=None):
        settings = get_s3_settings()
        self.bucket_name = bucket_name or settings.bucket
        self.s3_client = None
        self._initialize_client(settings)

    def _initialize_client(self, settings):
        """Initialize the S3 client and create the bucket if needed"""
        try:
            self.s3_client = get_s3_client(settings)
            if ensure_bucket(self.s3_client, self.bucket_name):
                _report("success", f"✅ Created storage bucket: {self.bucket_name}")
        except Exception as e:
            _report("error", f"❌ Failed to connect to storage bucket '{self.bucket_name}' at {settings.endpoint}: {str(e)}")
            raise

    def _require_client(self):
        if not self.s3_client:
            raise Exception("Storage client not initialized")

    def _describe(self, obj):
        return {
            'name': obj['Key'],
            'url': f"s3://{self.bucket_name}/{obj['Key']}",
            'size': obj['Size'],
            'updated': obj['LastModified'].isoformat(),
            'filename': os.path.basename(obj['Key'])
        }

    def upload_image(self, file_data, filename=None):
        """Upload an image file to storage"""
        self._require_client()
        try:
            # Generate unique filename if not provided
            if not filename:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                unique_id = str(uuid.uuid4())[:8]
                filename = f"images/{timestamp}_{unique_id}_{file_data.name}"
            else:
                filename = f"images/{filename}"

            # Reset file pointer to beginning
            file_data.seek(0)
            self.s3_client.upload_fileobj(file_data, self.bucket_name, filename)
            _report("success", f"✅ Uploaded {file_data.name} to storage")

            return {
                'filename': filename,
                'url': f"s3://{self.bucket_name}/{filename}",
                'size': 0,  # Not essential, set to 0
                'uploaded_at': datetime.now().isoformat()
            }
        except Exception as e:
            _report("error", f"❌ Failed to upload {file_data.name}: {str(e)}")
            raise

    def list_images(self, prefix="images/"):
        """List all images in the bucket (all pages, not just the first 1000)"""
        self._require_client()
        try:
            return [
                self._describe(obj)
                for obj in iter_objects(self.s3_client, self.bucket_name, prefix)
                if obj['Key'].lower().endswith(IMAGE_EXTENSIONS)
            ]
        except Exception as e:
            _report("error", f"❌ Failed to list images: {str(e)}")
            return []

    def list_annotations(self, prefix="annotations/"):
        """List all annotation files in the bucket (all pages, not just the first 1000)"""
        self._require_client()
        try:
            # Look for JSON files, text files, or numbered files (Label Studio format)
            return [
                self._describe(obj)
                for obj in iter_objects(self.s3_client, self.bucket_name, prefix)
                if obj['Key'].lower().endswith(('.json', '.txt')) or obj['Key'].split('/')[-1].isdigit()
            ]
        except Exception as e:
            _report("error", f"❌ Failed to list annotations: {str(e)}")
            return []

    def download_image(self, blob_name):
        """Download an image from storage"""
        self._require_client()
        try:
            file_data = io.BytesIO()
            self.s3_client.download_fileobj(self.bucket_name, blob_name, file_data)
            file_data.seek(0)
            return file_data
        except Exception as e:
            _report("error", f"❌ Failed to download {blob_name}: {str(e)}")
            raise

    def delete_image(self, blob_name):
        """Delete an image from storage"""
        self._require_client()
        try:
            self.s3_client.delete_object(Bucket=self.bucket_name, Key=blob_name)
            _report("success", f"✅ Deleted {blob_name} from storage")
        except Exception as e:
            _report("error", f"❌ Failed to delete {blob_name}: {str(e)}")
            raise

    def get_image_url(self, blob_name):
        """Get the S3 URL of an image"""
        self._require_client()
        return f"s3://{self.bucket_name}/{blob_name}"


class StorageManager:
    """Unified storage manager backed by S3-compatible storage"""

    def __init__(self, bucket_name=None):
        """
        Initialize storage manager with the S3 provider

        Args:
            bucket_name: bucket name (defaults to S3_BUCKET)
        """
        self.bucket_name = bucket_name
        self.provider = S3Provider(self.bucket_name)

    def upload_image(self, file_data, filename=None):
        """Upload an image file to storage"""
        return self.provider.upload_image(file_data, filename)

    def list_images(self, prefix="images/"):
        """List all images in storage"""
        return self.provider.list_images(prefix)

    def list_annotations(self, prefix="annotations/"):
        """List all annotation files in storage"""
        return self.provider.list_annotations(prefix)

    def download_image(self, blob_name):
        """Download an image from storage"""
        return self.provider.download_image(blob_name)

    def delete_image(self, blob_name):
        """Delete an image from storage"""
        return self.provider.delete_image(blob_name)

    def get_image_url(self, blob_name):
        """Get the URL of an image in storage"""
        return self.provider.get_image_url(blob_name)


def get_storage_manager(bucket_name=None):
    """Get or create storage manager instance (for Streamlit environments)"""
    # Always create a new instance to avoid session state issues
    try:
        return StorageManager(bucket_name)
    except Exception as e:
        _report("error", f"Failed to create storage manager: {str(e)}")
        return None
