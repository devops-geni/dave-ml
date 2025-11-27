"""
Firebase service module for Football Analysis System
Handles authentication, storage, and database operations
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
from datetime import timedelta
import cv2

try:
    import firebase_admin
    from firebase_admin import credentials, firestore, storage, db
    from google.cloud.storage import Client
    FIREBASE_AVAILABLE = True
except ImportError:
    FIREBASE_AVAILABLE = False
    logging.warning("Firebase dependencies not available. Install with: pip install firebase-admin google-cloud-storage")

logger = logging.getLogger(__name__)

class FirebaseService:
    """Service class for Firebase operations"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.firebase_enabled = config.get('FIREBASE_ENABLED', False)
        
        if not self.firebase_enabled:
            logger.info("Firebase integration disabled")
            return
            
        if not FIREBASE_AVAILABLE:
            logger.error("Firebase dependencies not available")
            self.firebase_enabled = False
            return
            
        try:
            self._initialize_firebase()
            logger.info("Firebase service initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Firebase: {e}")
            self.firebase_enabled = False
    
    def _initialize_firebase(self):
        """Initialize Firebase with credentials from environment variables"""
        # Check if already initialized
        if firebase_admin._apps:
            logger.info("Firebase already initialized")
            return
            
        # Get credentials from environment variables
        project_id = os.getenv('FIREBASE_PROJECT_ID')
        private_key_id = os.getenv('FIREBASE_PRIVATE_KEY_ID')
        private_key = os.getenv('FIREBASE_PRIVATE_KEY')
        client_email = os.getenv('FIREBASE_CLIENT_EMAIL')
        client_id = os.getenv('FIREBASE_CLIENT_ID')
        storage_bucket = os.getenv('FIREBASE_STORAGE_BUCKET')
        database_url = os.getenv('FIREBASE_DATABASE_URL')
        
        # Log the configuration being used (without sensitive data)
        logger.info(f"Firebase config - Project: {project_id}, Bucket: {storage_bucket}, DB URL: {database_url}")
        
        # Validate required environment variables
        if not all([project_id, private_key_id, private_key, client_email, client_id, storage_bucket]):
            raise ValueError("Missing required Firebase environment variables")
        
        # Clean up private key - handle various formats
        cleaned_private_key = private_key
        if '\\n' in private_key:
            cleaned_private_key = private_key.replace('\\n', '\n')
        elif '\\r\\n' in private_key:
            cleaned_private_key = private_key.replace('\\r\\n', '\n')
        
        # Ensure proper PEM format
        if not cleaned_private_key.startswith('-----BEGIN PRIVATE KEY-----'):
            if cleaned_private_key.startswith('"') and cleaned_private_key.endswith('"'):
                cleaned_private_key = cleaned_private_key[1:-1]
        
        # Create credentials dictionary
        cred_dict = {
            "type": "service_account",
            "project_id": project_id,
            "private_key_id": private_key_id,
            "private_key": cleaned_private_key,
            "client_email": client_email,
            "client_id": client_id,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
            "client_x509_cert_url": f"https://www.googleapis.com/robot/v1/metadata/x509/{client_email}"
        }
        
        cred = credentials.Certificate(cred_dict)
        
        # Initialize Firebase Admin SDK
        # firebase_admin.initialize_app(cred, {
        #     'storageBucket': storage_bucket,
        #     'databaseURL': database_url
        # })
        firebase_admin.initialize_app(cred, {
            'storageBucket': storage_bucket
        })
        
        # Initialize services
        self.db = firestore.client()
        self.storage_bucket = storage.bucket()
        self.rtdb = None
        
    # def upload_file_(self, file_path: str, destination_blob_name: str) -> Optional[str]:
    #     """Upload a file to Firebase Storage"""
    #     if not self.firebase_enabled:
    #         logger.warning("Firebase not enabled, skipping file upload")
    #         return None
            
    #     try:
    #         file_path = Path(file_path)
    #         if not file_path.exists():
    #             logger.error(f"File not found: {file_path}")
    #             return None
                
    #         blob = self.storage_bucket.blob(destination_blob_name)
    #         blob.upload_from_filename(str(file_path))
            
    #         # Make the blob publicly readable
    #         blob.make_public()
            
    #         public_url = blob.public_url
    #         logger.info(f"File uploaded successfully: {public_url}")
    #         return public_url
            
    #     except Exception as e:
    #         logger.error(f"Failed to upload file {file_path}: {e}")
    #         return None
    

    def upload_file(self, file_path: str, destination_blob_name: str) -> Optional[str]:
        """Upload a file to Firebase Storage using Signed URLs (works with UBLA)."""
        if not self.firebase_enabled:
            logger.warning("Firebase not enabled, skipping file upload")
            return None

        try:
            file_path = Path(file_path)
            if not file_path.exists():
                logger.error(f"File not found: {file_path}")
                return None

            blob = self.storage_bucket.blob(destination_blob_name)
            blob.upload_from_filename(str(file_path))

            # ❌ REMOVE - UBLA blocks all ACLs
            # blob.make_public()

            # Generate a signed URL (valid for 7 days)
            signed_url = blob.generate_signed_url(
                version="v4",
                expiration=timedelta(days=7),
                method="GET"
            )

            logger.info(f"File uploaded successfully: {signed_url}")
            return signed_url

        except Exception as e:
            logger.error(f"Failed to upload file {file_path}: {e}")
            return None
    def upload_analysis_results(self, task_id: str, results: Dict[str, Any], 
                               output_dir: str) -> Dict[str, Any]:
        """Upload analysis results to Firebase"""
        if not self.firebase_enabled:
            logger.warning("Firebase not enabled, skipping results upload")
            return {}
            
        try:
            # Prepare results for Firebase
            # Sanitize highlights to remove non-serializable objects (e.g., NumPy arrays)
            raw_highlights = results.get('highlights', [])
            sanitized_highlights: List[Any] = []
            for item in raw_highlights:
                try:
                    # Expected format per readme: [start, end, name, conf, inStart, inEnd, playerImageNumpyArray]
                    if isinstance(item, (list, tuple)):
                        values = list(item)
                        # Build an object (dict) to avoid nested arrays in Firestore
                        highlight_obj = {
                            'clipStartFrame': int(values[0]) if len(values) > 0 else None,
                            'clipEndFrame': int(values[1]) if len(values) > 1 else None,
                            'actionName': values[2] if len(values) > 2 else None,
                            'confidence': float(values[3]) if len(values) > 3 else None,
                            'inClipActionStartFrame': int(values[4]) if len(values) > 4 else None,
                            'inClipActionEndFrame': int(values[5]) if len(values) > 5 else None
                        }
                        sanitized_highlights.append(highlight_obj)
                    elif isinstance(item, dict):
                        # Drop any image/array fields
                        filtered = {k: v for k, v in item.items() if 'image' not in k.lower() and 'array' not in k.lower()}
                        sanitized_highlights.append(filtered)
                except Exception:
                    # If one entry fails to sanitize, skip it
                    continue

            # Sanitize statistics to ensure built-in numeric types
            def _coerce_scalar(value: Any) -> Any:
                try:
                    import numpy as np  # type: ignore
                    if isinstance(value, np.generic):
                        return value.item()
                except Exception:
                    pass
                return value

            statistics = results.get('statistics', {})
            if isinstance(statistics, dict):
                statistics = {
                    key: (
                        {k2: _coerce_scalar(v2) for k2, v2 in val.items()} if isinstance(val, dict)
                        else _coerce_scalar(val)
                    )
                    for key, val in statistics.items()
                }

            # Build goal/assist clips list in order and generate compilation + manifest
            manifest: Dict[str, Any] = {
                'uploadId': task_id,
                'assets': {
                    'compilation': None,
                    'clips': []
                }
            }

            def _clip_filename(action: str, start_frame: int, end_frame: int) -> str:
                return f"{action}_{start_frame}-{end_frame}.mp4"

            def _thumb_filename(action: str, start_frame: int, end_frame: int) -> Optional[str]:
                # Goals/assists store a -start.jpg crop
                return f"{action}_{start_frame}-{end_frame}-start.jpg"

            def _gather_action_clips(actions: List[str]) -> List[Tuple[str, str, int, int]]:
                clips: List[Tuple[str, str, int, int]] = []  # (action, filename, s, e)
                for item in sanitized_highlights:
                    try:
                        action = item.get('actionName')
                        if action not in actions:
                            continue
                        s = int(item.get('clipStartFrame'))
                        e = int(item.get('clipEndFrame'))
                        if s is None or e is None:
                            continue
                        filename = _clip_filename(action, s, e)
                        clips.append((action, filename, s, e))
                    except Exception:
                        continue
                # sort by start frame to ensure chronological compilation
                clips.sort(key=lambda x: x[2])
                return clips

            def _concat_videos(video_files: List[Path], destination: Path) -> Optional[Dict[str, Any]]:
                if not video_files:
                    return None
                # Initialize writer using the first clip's properties
                cap0 = cv2.VideoCapture(str(video_files[0]))
                if not cap0.isOpened():
                    return None
                fps = cap0.get(cv2.CAP_PROP_FPS) or 30
                width = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap0.release()

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                destination.parent.mkdir(parents=True, exist_ok=True)
                out = cv2.VideoWriter(str(destination), fourcc, fps, (width, height))

                duration_acc_ms = 0
                clip_timings: List[Tuple[str, int, int]] = []  # (filename, startMs, endMs)
                for vf in video_files:
                    cap = cv2.VideoCapture(str(vf))
                    if not cap.isOpened():
                        continue
                    vfps = cap.get(cv2.CAP_PROP_FPS) or fps
                    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    if vw != width or vh != height:
                        # Resize frames to match
                        resize_needed = True
                    else:
                        resize_needed = False

                    frames_written = 0
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        if resize_needed:
                            frame = cv2.resize(frame, (width, height))
                        out.write(frame)
                        frames_written += 1
                    cap.release()
                    duration_ms = int(frames_written / vfps * 1000)
                    clip_timings.append((vf.name, duration_acc_ms, duration_acc_ms + duration_ms))
                    duration_acc_ms += duration_ms

                out.release()

                return {
                    'url': None,  # to be filled after upload
                    'durationMs': duration_acc_ms,
                    'thumbnailUrl': None,  # optional
                    'clipTimings': [
                        {
                            'filename': fn,
                            'startMsInCompilation': s,
                            'endMsInCompilation': e
                        } for (fn, s, e) in clip_timings
                    ]
                }

            output_path = Path(output_dir)

            # Prepare manifest clips entries and build compilation if possible
            try:
                clip_entries = _gather_action_clips(["goal", "assist"])  # include assists too
                clip_paths: List[Path] = []
                sequence = 1
                for action, filename, s, e in clip_entries:
                    clip_path = (output_path / filename)
                    if clip_path.exists():
                        clip_paths.append(clip_path)
                        # thumbnail
                        thumb = output_path / 'images' / _thumb_filename(action, s, e)
                        manifest['assets']['clips'].append({
                            'goalId': f"{action}_{s}_{e}",  # backward-compatible key name
                            'goalSlug': action,               # may be 'goal' or 'assist'
                            'actionSlug': action,
                            'sequence': sequence,
                            'filename': filename,
                            'url': None,  # filled post-upload
                            'thumbnailFilename': thumb.name if thumb.exists() else None,
                            'thumbnailUrl': None,
                            'durationMs': None,
                            'startMsInCompilation': None,
                            'endMsInCompilation': None
                        })
                        sequence += 1
                # Build compilation if we have at least one clip
                compilation_meta = None
                if clip_paths:
                    compilation_file = output_path / 'compilation.mp4'
                    compilation_meta = _concat_videos(clip_paths, compilation_file)
                    if compilation_meta:
                        manifest['assets']['compilation'] = compilation_meta
            except Exception as e:
                logger.warning(f"Failed to build compilation/manifest: {e}")

            firebase_results = {
                'task_id': task_id,
                'timestamp': datetime.now().isoformat(),
                'statistics': statistics,
                'highlights': sanitized_highlights,
                'files': {},
                'status': 'completed'
            }
            
            # Upload highlight videos and images
            if output_path.exists():
                # Upload video files
                for video_file in output_path.glob("*.mp4"):
                    blob_name = f"highlights/{task_id}/{video_file.name}"
                    public_url = self.upload_file(str(video_file), blob_name)
                    if public_url:
                        firebase_results['files'][video_file.name] = {
                            'type': 'video',
                            'url': public_url,
                            'size': video_file.stat().st_size,
                            'local_path': str(video_file)
                        }
                        # If this is the compilation, expose top-level URL immediately
                        if video_file.name == 'compilation.mp4':
                            firebase_results['highlightsVideoUrl'] = public_url
                
                # Upload image files
                images_dir = output_path / "images"
                if images_dir.exists():
                    for image_file in images_dir.glob("*.jpg"):
                        blob_name = f"player_crops/{task_id}/{image_file.name}"
                        public_url = self.upload_file(str(image_file), blob_name)
                        if public_url:
                            firebase_results['files'][image_file.name] = {
                                'type': 'image',
                                'url': public_url,
                                'size': image_file.stat().st_size,
                                'local_path': str(image_file)
                            }

                # If we built a manifest, enrich it with URLs and durations and upload manifest.json
                if manifest['assets']['clips']:
                    # Fill per-clip URLs, thumbnails, and durations if available
                    # Duration can be estimated from file if needed
                    def _get_duration_ms(path: Path) -> Optional[int]:
                        try:
                            cap = cv2.VideoCapture(str(path))
                            if not cap.isOpened():
                                return None
                            fps_local = cap.get(cv2.CAP_PROP_FPS) or 30
                            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                            cap.release()
                            return int(frames / fps_local * 1000)
                        except Exception:
                            return None

                    # Map of filename -> timing from compilation if present
                    timing_map: Dict[str, Tuple[int, int]] = {}
                    if manifest['assets']['compilation'] and manifest['assets']['compilation'].get('clipTimings'):
                        for t in manifest['assets']['compilation']['clipTimings']:
                            timing_map[t['filename']] = (t['startMsInCompilation'], t['endMsInCompilation'])

                    for clip in manifest['assets']['clips']:
                        fn = clip['filename']
                        file_meta = firebase_results['files'].get(fn)
                        if file_meta:
                            clip['url'] = file_meta['url']
                            # duration
                            duration_ms = _get_duration_ms(output_path / fn)
                            clip['durationMs'] = duration_ms
                        # thumbnail
                        thumb_fn = clip.get('thumbnailFilename')
                        if thumb_fn and thumb_fn in firebase_results['files']:
                            clip['thumbnailUrl'] = firebase_results['files'][thumb_fn]['url']
                        # timings
                        if fn in timing_map:
                            s, e = timing_map[fn]
                            clip['startMsInCompilation'] = s
                            clip['endMsInCompilation'] = e

                    # Attach compilation URL if present
                    if manifest['assets']['compilation']:
                        comp_meta = manifest['assets']['compilation']
                        comp_file_meta = firebase_results['files'].get('compilation.mp4')
                        if comp_file_meta:
                            comp_meta['url'] = comp_file_meta['url']
                            # Expose a top-level field for clients expecting a single highlights URL
                            firebase_results['highlightsVideoUrl'] = comp_file_meta['url']
                        else:
                            # Fallback to first clip if compilation upload is missing
                            if manifest['assets']['clips']:
                                first_fn = manifest['assets']['clips'][0]['filename']
                                first_meta = firebase_results['files'].get(first_fn)
                                if first_meta:
                                    firebase_results['highlightsVideoUrl'] = first_meta['url']

                    # Write manifest.json locally and upload
                    manifest_path = output_path / 'manifest.json'
                    try:
                        with open(manifest_path, 'w') as mf:
                            json.dump(manifest, mf, indent=2)
                        m_url = self.upload_file(str(manifest_path), f"highlights/{task_id}/manifest.json")
                        if m_url:
                            firebase_results['files']['manifest.json'] = {
                                'type': 'json',
                                'url': m_url,
                                'size': manifest_path.stat().st_size,
                                'local_path': str(manifest_path)
                            }
                    except Exception as e:
                        logger.warning(f"Failed to write/upload manifest.json: {e}")

            # Attach manifest structure to Firestore payload for API consumption
            if manifest['assets']['clips']:
                firebase_results['manifest'] = manifest
            
            # Store results in Firestore
            try:
                logger.debug(f"Attempting to write to Firestore for task {task_id}")
                doc_ref = self.db.collection('analysis_results').document(task_id)
                doc_ref.set(firebase_results)
                logger.debug("Firestore write successful")
            except Exception as firestore_error:
                logger.error(f"Firestore write failed: {firestore_error}")
                raise
            
            # Store in Realtime Database for real-time access
            # if getattr(self, 'rtdb', None):
            #     try:
            #         logger.debug(f"Attempting to write to Realtime Database for task {task_id}")
            #         self.rtdb.child('analysis_results').child(task_id).set(firebase_results)
            #         logger.debug("Realtime Database write successful")
            #     except Exception as rtdb_error:
            #         logger.error(f"Realtime Database write failed: {rtdb_error}")
            #         # Don't fail if RTDB fails, Firestore is primary
            
            logger.info(f"Analysis results uploaded to Firebase for task {task_id}")
            return firebase_results
            
        except Exception as e:
            logger.error(f"Failed to upload analysis results: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return {}
    
    def get_analysis_results(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve analysis results from Firebase"""
        if not self.firebase_enabled:
            logger.warning("Firebase not enabled, cannot retrieve results")
            return None
            
        try:
            # Try Firestore first
            doc_ref = self.db.collection('analysis_results').document(task_id)
            doc = doc_ref.get()
            
            if doc.exists:
                return doc.to_dict()
            
            # Try Realtime Database if available (optional)
            rtdb = getattr(self, 'rtdb', None)
            if rtdb is not None:
                rtdb_data = rtdb.child('analysis_results').child(task_id).get()
                if rtdb_data:
                    return rtdb_data
            
            logger.warning(f"Analysis results not found for task {task_id}")
            return None
            
        except Exception as e:
            logger.error(f"Failed to retrieve analysis results: {e}")
            return None
    
    def list_analysis_tasks(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List recent analysis tasks"""
        if not self.firebase_enabled:
            logger.warning("Firebase not enabled, cannot list tasks")
            return []
            
        try:
            # Get from Firestore
            docs = self.db.collection('analysis_results').order_by('timestamp', direction=firestore.Query.DESCENDING).limit(limit).stream()
            
            tasks = []
            for doc in docs:
                task_data = doc.to_dict()
                task_data['id'] = doc.id
                tasks.append(task_data)
            
            return tasks
            
        except Exception as e:
            logger.error(f"Failed to list analysis tasks: {e}")
            return []
    
    def delete_analysis_results(self, task_id: str) -> bool:
        """Delete analysis results from Firebase"""
        if not self.firebase_enabled:
            logger.warning("Firebase not enabled, cannot delete results")
            return False
            
        try:
            # Delete from Firestore
            self.db.collection('analysis_results').document(task_id).delete()
            
            # Delete from Realtime Database if available (optional)
            rtdb = getattr(self, 'rtdb', None)
            if rtdb is not None:
                rtdb.child('analysis_results').child(task_id).delete()
            
            logger.info(f"Analysis results deleted for task {task_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete analysis results: {e}")
            return False
