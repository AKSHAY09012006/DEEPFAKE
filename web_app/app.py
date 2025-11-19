import streamlit as st
import subprocess
import os
import json
import tempfile
import shutil
import sys
import requests
from pathlib import Path
from urllib.parse import urlparse

# Page configuration with better styling
st.set_page_config(
    page_title='Deepfake Detection',
    page_icon='🎭',
    layout='wide',
    initial_sidebar_state='expanded'
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 0.5rem 1rem;
        border: none;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #764ba2 0%, #667eea 100%);
        transform: scale(1.02);
    }
    .video-preview-container {
        max-width: 200px;
        margin: 0 auto;
    }
    .video-preview-container video {
        width: 100%;
        max-width: 200px;
        height: auto;
    }
    .result-card {
        border-radius: 15px;
        padding: 2rem;
        margin: 2rem 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
    }
    .metric-box {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

def download_video_from_url(url, output_path, max_size_mb=500):
    """Download video from URL (direct link or YouTube)"""
    try:
        # Check if it's a YouTube URL
        if 'youtube.com' in url or 'youtu.be' in url:
            try:
                import yt_dlp
                
                ydl_opts = {
                    'format': 'best[height<=720]/best',  # Limit to 720p max
                    'outtmpl': output_path,
                    'quiet': True,
                    'no_warnings': True,
                }
                
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([url])
                
                if os.path.exists(output_path):
                    return True, "Video downloaded successfully"
                else:
                    # yt-dlp might add extension, find the file
                    base = os.path.splitext(output_path)[0]
                    for ext in ['.mp4', '.webm', '.mkv', '.m4a']:
                        if os.path.exists(base + ext):
                            shutil.move(base + ext, output_path)
                            return True, "Video downloaded successfully"
                    return False, "Downloaded file not found"
                    
            except ImportError:
                return False, "yt-dlp not installed. Install with: pip install yt-dlp"
            except Exception as e:
                return False, f"YouTube download failed: {str(e)}"
        
        else:
            # Direct video link
            try:
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                }
                response = requests.get(url, headers=headers, stream=True, timeout=30)
                response.raise_for_status()
                
                # Check content type
                content_type = response.headers.get('content-type', '')
                if 'video' not in content_type and 'application/octet-stream' not in content_type:
                    return False, f"URL does not point to a video file (content-type: {content_type})"
                
                # Check file size
                content_length = response.headers.get('content-length')
                if content_length:
                    size_mb = int(content_length) / (1024 * 1024)
                    if size_mb > max_size_mb:
                        return False, f"Video too large ({size_mb:.1f}MB). Maximum: {max_size_mb}MB"
                
                # Download with progress
                total_size = 0
                with open(output_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            total_size += len(chunk)
                            if content_length and total_size > max_size_mb * 1024 * 1024:
                                os.remove(output_path)
                                return False, f"Video too large. Maximum: {max_size_mb}MB"
                
                if os.path.getsize(output_path) == 0:
                    os.remove(output_path)
                    return False, "Downloaded file is empty"
                
                return True, "Video downloaded successfully"
                
            except requests.exceptions.RequestException as e:
                return False, f"Download failed: {str(e)}"
            except Exception as e:
                return False, f"Error downloading video: {str(e)}"
    
    except Exception as e:
        return False, f"Unexpected error: {str(e)}"

def process_video(vid_path, fps, device, uploaded_name=None, video_url=None):
    """Process video for deepfake detection"""
    # Create directories
    frames_dir = os.path.join(os.path.dirname(vid_path), 'frames')
    faces_dir = os.path.join(os.path.dirname(vid_path), 'faces')
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(faces_dir, exist_ok=True)
    
    # Ensure results directory exists
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    results_path = results_dir / 'report.json'
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Step 1: Face Detection
    status_text.info('Step 1/2: Extracting frames and detecting faces...')
    progress_bar.progress(25)
    
    try:
        cmd = [
            sys.executable, 'src/face_detect.py',
            '--video', vid_path,
            '--frames_dir', frames_dir,
            '--faces_dir', faces_dir,
            '--fps', str(fps)
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        progress_bar.progress(50)
        st.success('Face detection completed!')
        
    except subprocess.CalledProcessError as e:
        error_msg = e.stderr if e.stderr else e.stdout
        st.error('Face detection failed')
        
        with st.expander("Error Details", expanded=False):
            st.code(error_msg)
            if e.stdout:
                st.text("Output:")
                st.code(e.stdout)
        
        return None
    
    # Step 2: Inference
    status_text.info('Step 2/2: Running inference...')
    progress_bar.progress(75)
    
    try:
        cmd2 = [
            sys.executable, 'src/inference.py',
            '--faces_dir', faces_dir,
            '--out', str(results_path),
            '--device', device
        ]
        result2 = subprocess.run(
            cmd2,
            capture_output=True,
            text=True,
            check=True
        )
        progress_bar.progress(100)
        
    except subprocess.CalledProcessError as e:
        error_msg = e.stderr if e.stderr else e.stdout
        st.error('Inference failed')
        
        with st.expander("Error Details", expanded=False):
            st.code(error_msg)
            if e.stdout:
                st.text("Output:")
                st.code(e.stdout)
        
        return None
    
    return results_path

# Initialize session state
if 'video_ready' not in st.session_state:
    st.session_state.video_ready = False
if 'vid_path' not in st.session_state:
    st.session_state.vid_path = None
if 'video_name' not in st.session_state:
    st.session_state.video_name = None
if 'video_source' not in st.session_state:
    st.session_state.video_source = None
if 'fps' not in st.session_state:
    st.session_state.fps = 3
if 'device' not in st.session_state:
    st.session_state.device = 'cpu'

# Header
st.markdown('<h1 class="main-header">🎭 Deepfake Detection System</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("Instructions")
    st.markdown("""
    1. Upload a video file OR paste a video URL
    2. Preview the video
    3. Click "Check" button to detect deepfakes
    4. View results and scores
    """)
    st.markdown("---")
    st.info("**Tip:** Use short videos (< 1 min) for faster processing")
    st.info("**Supported:** Direct video links and YouTube URLs")

# Main content
tab1, tab2 = st.tabs(["Upload Video", "Paste Video URL"])

with tab1:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Upload Video File")
        uploaded = st.file_uploader(
            'Choose a video file',
            type=['mp4', 'mov', 'avi'],
            help="Supported formats: MP4, MOV, AVI",
            key="uploader"
        )
    
    with col2:
        st.subheader("Settings")
        fps_upload = st.slider("Frames per second", min_value=1, max_value=10, value=3, help="Higher FPS = more frames but slower processing", key="fps1")
        device_upload = st.selectbox("Device", ["cpu", "cuda"], index=0, disabled=True, help="CUDA requires GPU support", key="device1")
    
    if uploaded is not None:
        tmpdir = tempfile.mkdtemp()
        vid_path = os.path.join(tmpdir, 'input.mp4')
        video_name = uploaded.name
        
        try:
            with open(vid_path, 'wb') as f:
                f.write(uploaded.read())
            
            # Video preview - VERY SMALL SIZE
            st.markdown("---")
            col_preview1, col_preview2, col_preview3 = st.columns([2, 1, 2])
            with col_preview2:
                st.markdown("### Video Preview")
                # Make video smaller with custom width
                st.markdown('<div class="video-preview-container">', unsafe_allow_html=True)
                st.video(vid_path, format='video/mp4')
                st.markdown('</div>', unsafe_allow_html=True)
            
            # File info
            file_size = uploaded.size / (1024 * 1024)  # MB
            st.caption(f"**File:** {uploaded.name} | **Size:** {file_size:.2f} MB")
            
            # Store in session state
            st.session_state.video_ready = True
            st.session_state.vid_path = vid_path
            st.session_state.video_name = video_name
            st.session_state.video_source = "upload"
            st.session_state.fps = fps_upload
            st.session_state.device = device_upload
            
            # Check button - appears after video is uploaded
            st.markdown("---")
            if st.button('Check Video', type='primary', use_container_width=True, key="check_upload"):
                results_path = process_video(vid_path, fps_upload, device_upload, video_name, None)
                st.session_state.results_path = results_path
                st.rerun()
            
        except Exception as e:
            st.error(f'Error saving file: {str(e)}')
            st.session_state.video_ready = False

with tab2:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Paste Video URL")
        video_url = st.text_input(
            'Enter video URL',
            placeholder='https://example.com/video.mp4 or https://youtube.com/watch?v=...',
            help="Supports direct video links and YouTube URLs",
            key="url_input"
        )
    
    with col2:
        st.subheader("Settings")
        fps_url = st.slider("Frames per second", min_value=1, max_value=10, value=3, help="Higher FPS = more frames but slower processing", key="fps2")
        device_url = st.selectbox("Device", ["cpu", "cuda"], index=0, disabled=True, help="CUDA requires GPU support", key="device2")
    
    # Check if we have a downloaded video ready from URL
    url_video_ready = (st.session_state.get('video_source') == 'url' and 
                      st.session_state.get('vid_path') and 
                      os.path.exists(st.session_state.get('vid_path', '')))
    
    if video_url:
        # Validate URL
        try:
            parsed = urlparse(video_url)
            if not parsed.scheme or not parsed.netloc:
                st.warning("Please enter a valid URL (e.g., https://example.com/video.mp4)")
            else:
                # Download button
                if st.button("Download Video", type="primary", key="download_btn"):
                    tmpdir = tempfile.mkdtemp()
                    vid_path = os.path.join(tmpdir, 'input.mp4')
                    video_name = "Downloaded Video"
                    
                    with st.spinner("Downloading video... This may take a while..."):
                        success, message = download_video_from_url(video_url, vid_path)
                    
                    if success and os.path.exists(vid_path):
                        st.success(f"{message}")
                        
                        # Store in session state immediately
                        st.session_state.video_ready = True
                        st.session_state.vid_path = vid_path
                        st.session_state.video_name = video_name
                        st.session_state.video_source = "url"
                        st.session_state.video_url = video_url
                        st.session_state.fps = fps_url
                        st.session_state.device = device_url
                        st.session_state.tmpdir = tmpdir  # Store temp dir to prevent cleanup
                        
                        # File info
                        file_size = os.path.getsize(vid_path) / (1024 * 1024)
                        st.caption(f"**Source:** {video_url[:60]}... | **Size:** {file_size:.2f} MB")
                        
                        # Check button
                        st.markdown("---")
                        if st.button("Check Video", type="primary", use_container_width=True, key="check_url_immediate"):
                            results_path = process_video(vid_path, fps_url, device_url, video_name, video_url)
                            st.session_state.results_path = results_path
                            st.rerun()
                    else:
                        st.error(f"{message}")
                        if os.path.exists(vid_path):
                            os.remove(vid_path)
                        st.session_state.video_ready = False
        except Exception as e:
            st.error(f"Invalid URL: {str(e)}")
            st.session_state.video_ready = False
    
    # Show check button if video is ready from URL (after rerun)
    if url_video_ready:
        vid_path = st.session_state.vid_path
        video_url_display = st.session_state.get('video_url', '')
        
        # File info
        if os.path.exists(vid_path):
            file_size = os.path.getsize(vid_path) / (1024 * 1024)
            st.caption(f"**Source:** {video_url_display[:60]}... | **Size:** {file_size:.2f} MB")
        
        # Check button - always visible if video is ready
        st.markdown("---")
        if st.button("Check Video", type="primary", use_container_width=True, key="check_url"):
            if os.path.exists(vid_path):
                results_path = process_video(vid_path, st.session_state.fps, st.session_state.device, 
                                           st.session_state.video_name, video_url_display)
                st.session_state.results_path = results_path
                st.rerun()
            else:
                st.error("Video file not found. Please download the video again.")

# Display results if available
if 'results_path' in st.session_state and st.session_state.results_path and st.session_state.results_path.exists():
    with open(st.session_state.results_path, 'r') as fh:
        rep = json.load(fh)
    
    st.markdown("---")
    st.markdown("## Analysis Results")
    
    # Get aggregate score
    agg_score = rep.get('aggregate_score', 0.0)
    num_faces = len(rep.get('faces', []))
    
    # Determine verdict
    is_deepfake = agg_score >= 0.5
    confidence = agg_score * 100 if is_deepfake else (1 - agg_score) * 100
    
    # Professional result display
    if is_deepfake:
        result_gradient = "linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%)"
        result_icon = ""
        result_text = "DEEPFAKE DETECTED"
        result_subtext = "This video has been identified as artificially generated"
        risk_level = "HIGH RISK"
    else:
        result_gradient = "linear-gradient(135deg, #51cf66 0%, #40c057 100%)"
        result_icon = ""
        result_text = "AUTHENTIC VIDEO"
        result_subtext = "This video appears to be genuine and unaltered"
        risk_level = "LOW RISK"
    
    # Main result card
    st.markdown(f"""
        <div style='background: {result_gradient}; border-radius: 15px; padding: 2.5rem; margin: 2rem 0; box-shadow: 0 8px 32px rgba(0,0,0,0.15);'>
            <div style='text-align: center; color: white;'>
                <h1 style='color: white; font-size: 2.5rem; margin: 0.5rem 0; font-weight: 700;'>{result_text}</h1>
                <p style='color: white; font-size: 1.2rem; margin: 0.5rem 0; opacity: 0.95;'>{result_subtext}</p>
                <div style='margin-top: 1.5rem; padding: 1rem; background: rgba(255,255,255,0.2); border-radius: 10px; display: inline-block;'>
                    <div style='font-size: 0.9rem; opacity: 0.9; margin-bottom: 0.5rem;'>CONFIDENCE LEVEL</div>
                    <div style='font-size: 2rem; font-weight: bold;'>{confidence:.1f}%</div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # Detailed metrics in columns
    col_met1, col_met2, col_met3 = st.columns(3)
    
    with col_met1:
        st.metric(
            label="Fake Score",
            value=f"{agg_score:.3f}",
            delta=f"{agg_score*100:.1f}%",
            delta_color="inverse"
        )
    
    with col_met2:
        st.metric(
            label="Faces Analyzed",
            value=num_faces,
            delta="faces detected"
        )
    
    with col_met3:
        st.metric(
            label="Risk Assessment",
            value=risk_level,
            delta="verification complete"
        )
    
    # Confidence bar
    st.markdown("### Confidence Breakdown")
    fake_percent = agg_score * 100
    real_percent = (1 - agg_score) * 100
    
    st.markdown(f"""
        <div style='background: #f0f2f6; border-radius: 10px; padding: 1rem; margin: 1rem 0;'>
            <div style='display: flex; justify-content: space-between; margin-bottom: 0.5rem;'>
                <span style='color: #ff6b6b; font-weight: bold;'>Fake: {fake_percent:.1f}%</span>
                <span style='color: #51cf66; font-weight: bold;'>Real: {real_percent:.1f}%</span>
            </div>
            <div style='display: flex; height: 30px; border-radius: 5px; overflow: hidden;'>
                <div style='background: linear-gradient(90deg, #ff6b6b 0%, #ee5a6f 100%); width: {fake_percent}%;'></div>
                <div style='background: linear-gradient(90deg, #51cf66 0%, #40c057 100%); width: {real_percent}%;'></div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # Analysis details (collapsible)
    with st.expander("Detailed Analysis Report", expanded=False):
        st.markdown("### Processing Information")
        st.write(f"- **Frames analyzed:** Based on {st.session_state.fps} FPS extraction rate")
        st.write(f"- **Faces detected:** {num_faces}")
        st.write(f"- **Analysis method:** Deep learning model inference")
        st.write(f"- **Score interpretation:** 0.0 = Real, 1.0 = Fake")
        if st.session_state.video_source == "url" and 'video_url' in st.session_state:
            st.write(f"- **Source:** {st.session_state.video_url}")
        
        if num_faces > 0:
            st.markdown("### Per-Face Scores")
            faces_data = rep.get('faces', [])
            for i, face in enumerate(faces_data[:10], 1):  # Show first 10
                score = face.get('score', 0.0)
                status = "Fake" if score >= 0.5 else "Real"
                st.write(f"Face {i}: {status} (Score: {score:.4f})")
            if len(faces_data) > 10:
                st.caption(f"... and {len(faces_data) - 10} more faces")
    
    st.success('Analysis complete!')
    
    # Optional: Add a button to clear and start over
    if st.button("Analyze Another Video", key="clear_session"):
        # Cleanup temp directories
        if 'tmpdir' in st.session_state:
            try:
                shutil.rmtree(st.session_state.tmpdir)
            except:
                pass
        # Reset session state
        for key in ['video_ready', 'vid_path', 'video_name', 'video_source', 
                   'video_url', 'results_path', 'tmpdir']:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

else:
    if not st.session_state.get('video_ready', False):
        st.info("Please upload a video file or paste a video URL to begin analysis")
        st.markdown("---")
        st.markdown("""
        ### About This Tool
        
        This is a **deepfake detection system** that:
        - Extracts frames from uploaded videos or video URLs
        - Detects faces using MTCNN
        - Analyzes faces using a trained deep learning model
        - Provides fake/real scores for each detected face
        
        **Supported Sources:**
        - Direct video file upload (MP4, MOV, AVI)
        - Direct video URLs (MP4, WebM, etc.)
        - YouTube video URLs
        
        **Note:** This is a demonstration model and should not be used for production purposes.
        """)
