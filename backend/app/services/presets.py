"""
Preset definitions for Aftertrace visual effects.

Each preset is a complete "vibe" configuration that controls:
- How points spawn and live
- How they're drawn (shape, size, trails)
- How they connect (grid lines)
- Color palette and effects

To add a new preset:
1. Add an entry to PRESETS dict
2. That's it - the pipeline reads from here automatically
"""

from typing import Any


# =============================================================================
# COLOR PALETTES
# =============================================================================

COLOR_PALETTES = {
    "clean_white": {
        "point": (255, 255, 255),
        "trail": (200, 200, 200),
        "line": (150, 150, 150),
        "glow": (255, 255, 255),
        "background_tint": None,
    },
    "neon_grid": {
        "point": (255, 255, 255),
        "trail": (200, 200, 200),
        "line": (100, 100, 100),
        "glow": (255, 255, 255),
        "background_tint": None,
    },
    "soft_pastel": {
        "point": (255, 180, 220),
        "trail": (180, 140, 200),
        "line": (120, 100, 140),
        "glow": (200, 150, 255),
        "background_tint": (20, 10, 30),
    },
    "alert": {
        "point": (0, 255, 80),
        "trail": (0, 200, 60),
        "line": (0, 150, 50),
        "glow": (0, 255, 100),
        "background_tint": None,
    },
    "cctv_green": {
        "point": (0, 255, 120),
        "trail": (0, 220, 100),
        "line": (0, 180, 80),
        "glow": (0, 255, 150),
        "background_tint": (0, 10, 5),
    },
    "thermal": {
        "point": (0, 120, 255),
        "trail": (0, 80, 200),
        "line": (0, 60, 150),
        "glow": (50, 150, 255),
        "background_tint": (10, 5, 0),
    },
    "ember": {
        "point": (80, 180, 255),
        "trail": (60, 140, 230),
        "line": (40, 100, 180),
        "glow": (100, 200, 255),
        "background_tint": (10, 5, 0),
    },
    "ice": {
        "point": (255, 220, 180),
        "trail": (255, 200, 150),
        "line": (200, 180, 130),
        "glow": (255, 230, 200),
        "background_tint": (10, 8, 5),
    },
    "void": {
        "point": (180, 180, 180),
        "trail": (100, 100, 100),
        "line": (50, 50, 50),
        "glow": (150, 150, 150),
        "background_tint": (0, 0, 0),
    },
    "data_green": {
        "point": (80, 255, 80),
        "trail": (60, 200, 60),
        "line": (40, 150, 40),
        "glow": (100, 255, 100),
        "background_tint": None,
    },
    "numeric_gold": {
        "point": (50, 200, 255),
        "trail": (40, 180, 230),
        "line": (30, 140, 180),
        "glow": (60, 220, 255),
        "background_tint": (5, 10, 15),
    },
    "catodic": {
        "point": (255, 255, 255),
        "trail": (200, 200, 200),
        "line": (255, 180, 100),
        "glow": (255, 160, 80),
        "background_tint": (8, 5, 3),
    },
    "biometric": {
        "point": (200, 255, 200),
        "trail": (180, 230, 180),
        "line": (100, 200, 150),
        "glow": (220, 255, 220),
        "background_tint": (5, 10, 5),
    },
    "particle_cream": {
        "point": (230, 235, 255),
        "trail": (200, 210, 240),
        "line": (150, 160, 180),
        "glow": (240, 245, 255),
        "background_tint": None,
    },
}


# =============================================================================
# PRESET DEFINITIONS
# =============================================================================

PRESETS: dict[str, dict[str, Any]] = {
    # =========================================================================
    # BLOB TRACKING (TouchDesigner style - NO TRAILS)
    # =========================================================================
    
    "blob_track": {
        "name": "Blob Track",
        "description": "Clean boxes with IDs and connections",
        
        # No point spawning - this effect uses contour detection
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,  # NO TRAILS
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        
        # Blob tracking - TouchDesigner style with visible video
        "text_mode": "blob_track",
        "blob_threshold": 18,
        "blob_blur": 11,
        "min_blob_area": 100,
        "max_blobs": 200,
        "max_connection_dist": 200,
        "label_scale": 0.35,
        "start_id": 100,
        "bg_alpha": 0.7,  # Show video at 70% brightness
    },
    
    # =========================================================================
    # NUMERIC AURA (Subject isolation - numbers on subject, video background)
    # =========================================================================
    
    "numeric_aura": {
        "name": "Numeric Aura",
        "description": "Subject becomes numbers, video background",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        
        # Numeric aura - subject isolation with video background
        "text_mode": "numeric_aura",
        "number_density": 0.05,
        "number_font_scale": 0.28,
        "start_number": 19000,
        "max_numbers": 4000,
    },
    
    # =========================================================================
    # THERMAL SCAN (Skepta "Ignorance is Bliss" style)
    # =========================================================================
    
    "ocular_overload": {
        "name": "Ocular Overload",
        "description": "retro computer overload",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,  
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "void",
        "blur_radius": 0,
        "glow_intensity": 0.2,
        "scanlines": False,    # we'll draw our own scanlines
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        "text_mode": "ocular_overload",
        
        # REQUIRED for eye tracking
        "detect_faces": True,
        "detect_mesh": True,
        "draw_mesh": False,
    },
    
    # =========================================================================
    # PARTICLE SILHOUETTE (bb.dere style - NO TRAILS)
    # =========================================================================
    
    "dither_trace": {
        "name": "Dither Trace",
        "description": "1-bit ink flow",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,  # NO TRAILS
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "void",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        
        "text_mode": "dither_trace",
        "blob_blur": 11,
    },
    
    # =========================================================================
    # CONTOUR TRACE (Edge detection - NO TRAILS)
    # =========================================================================
    
    "contour_trace": {
        "name": "Contour",
        "description": "Pure edge visualization",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,  # NO TRAILS
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0.4,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        "thick_edges": False,
        # How faint an edge has to be before it still counts. The visitor moves
        # this one; see ALTER_KEY.
        "edge_sensitivity": 1.0,
        
        "text_mode": "contour_trace",
    },
    
    # =========================================================================
    # FACE SCANNER (Clean minimal - MINIMAL TRAILS)
    # =========================================================================
    
    "face_scanner": {
        "name": "Face Scanner",
        "description": "Clean face detection",
        
        # No point tracking - pure face detection
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 0.75,  # Show video clearly
        
        # Clean white face detection
        "detect_faces": True,
        "face_boxes": True,
        "face_glow": False,
        "cctv_overlay": False,
        "biometric_data": True,  # Show data readouts
        "biometric_style": "clean",
    },
    
    # =========================================================================
    # MATRIX MODE (Green digital rain)
    # =========================================================================
    
    "matrix_mode": {
        "name": "Matrix Mode",
        "description": "Digital rain over subject",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        
        "text_mode": "matrix_mode",
    },
    
    # =========================================================================
    # SIGNAL MAP (Data visualization / bit mapping style)
    # =========================================================================
    
    "signal_map": {
        "name": "Signal Map",
        "description": "Data visualization overlay",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        
        "text_mode": "signal_map",
    },
    
    # =========================================================================
    # FACE MESH (468 points - NO TRAILS)
    # =========================================================================
    
    "face_mesh": {
        "name": "Face Mesh",
        "description": "468-point face landmarks",
        
        "spawn_per_beat": 10,
        "max_points": 40,
        
        "life_frames": 16,
        "trail_length": 0,  # NO TRAILS for cleaner mesh
        "trail_fade": False,
        
        "shape": "circle",
        "point_size": 1,
        "trace_thickness": 1,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "ice",
        "blur_radius": 0,
        "glow_intensity": 0.4,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 0.85,
        
        "detect_faces": True,
        "detect_mesh": True,
        "face_glow": True,
    },
    
    # =========================================================================
    # DATA BODY (Silhouette from text - NO TRAILS)
    # =========================================================================
    
    "data_body": {
        "name": "Data Body",
        "description": "Silhouette rebuilt from code",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,  # NO TRAILS
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 2,
        "trace_thickness": 1,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "data_green",
        "blur_radius": 0,
        "glow_intensity": 0.15,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 0.95,
        
        "text_mode": "data_body",
        "glyph_chars": "ABCDEF0123456789@#$%&",
        "glyph_cell_size": 7,
        "glyph_jitter": 2,
        "min_brightness": 30,
        "glyph_font_scale": 0.30,
        "invert_background": False,
    },
    
    "motion_flow": {
        "name": "Motion Flow",
        "description": "Curved flowing data trails",
        
        "spawn_per_beat": 15,
        "max_points": 100,
        
        "life_frames": 40,
        "trail_length": 35,      # Long trails
        "trail_fade": True,
        
        "shape": "circle",
        "point_size": 2,
        "trace_thickness": 1,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white", # Will be overridden by effect logic
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        
        # Motion Flow specific
        "text_mode": "motion_flow",
        "flow_color": (255, 200, 100), # Cyan/Blue-ish (BGR)
        "line_thickness": 1,
        "smoothing": True,
    },
    
    # =========================================================================
    # MOTION TRACE (Clean flowing lines - KEEP TRAILS)
    # =========================================================================
    
    "motion_trace": {
        "name": "Motion Trace",
        "description": "Elegant flowing motion trails",
        
        "spawn_per_beat": 30,
        "max_points": 100,
        
        "life_frames": 28,
        "trail_length": 20,  # TRAILS make sense here
        "trail_fade": True,
        
        "shape": "circle",
        "point_size": 2,
        "trace_thickness": 1,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0.2,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 0.9,
        "bg_alpha": 0.06,
    },
    
    # =========================================================================
    # GRID TRACE (Geometric network - SHORT TRAILS)
    # =========================================================================
    
    "grid_trace": {
        "name": "Grid",
        "description": "Geometric network",
        
        "spawn_per_beat": 20,
        "max_points": 80,
        
        "life_frames": 20,
        "trail_length": 8,  # Short trails for grid effect
        "trail_fade": True,
        
        "shape": "square",
        "point_size": 2,
        "trace_thickness": 1,
        
        "connect_points": True,
        "max_connect_distance": 60,
        "connection_thickness": 1,
        
        "color_mode": "neon_grid",
        "blur_radius": 0,
        "glow_intensity": 0.15,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 0.9,
    },
    
    # =========================================================================
    # THERMAL (Heat map - TRAILS for heat dissipation look)
    # =========================================================================
    
    "heat_map": {
        "name": "Thermal",
        "description": "Heat signature visualization",
        
        "spawn_per_beat": 35,
        "max_points": 120,
        
        "life_frames": 28,
        "trail_length": 16,  # Trails for heat dissipation
        "trail_fade": True,
        
        "shape": "circle",
        "point_size": 10,
        "trace_thickness": 5,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "thermal",
        "blur_radius": 12,
        "glow_intensity": 0.5,
        "scanlines": False,
        "high_contrast_bw": False,
        "use_colormap": True,
        
        "darken_factor": 0.85,
    },
    
    # =========================================================================
    # CATODIC CUBE (CRT depth)
    # =========================================================================
    
    "catodic_cube": {
        "name": "Catodic",
        "description": "CRT screen depth with RGB glitch",
        
        "spawn_per_beat": 10,
        "max_points": 40,
        
        "life_frames": 16,
        "trail_length": 10,
        "trail_fade": True,
        
        "shape": "square",
        "point_size": 3,
        "trace_thickness": 1,
        
        "connect_points": True,
        "max_connect_distance": 60,
        "connection_thickness": 1,
        
        "color_mode": "catodic",
        "blur_radius": 0,
        "glow_intensity": 0.35,
        "scanlines": True,
        "high_contrast_bw": False,
        
        "darken_factor": 0.78,
        
        "cube_mode": True,
        "depth_amount": 0.55,
        "wireframe_layers": 7,
        "wireframe_intensity": 0.85,
        "rgb_offset_px": 6,
        "glitch_frequency": 5,
        "glitch_strength": 0.45,
        "motion_amplify": 2.0,
    },
    
    # =========================================================================
    # EMBER TRAILS (Particle sparks - TRAILS for spark effect)
    # =========================================================================
    
    "ember_trails": {
        "name": "Ember",
        "description": "Spark trails following motion",
        
        "spawn_per_beat": 40,
        "max_points": 150,
        
        "life_frames": 18,
        "trail_length": 24,  # Trails for spark streaks
        "trail_fade": True,
        
        "shape": "diamond",
        "point_size": 3,
        "trace_thickness": 2,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "ember",
        "blur_radius": 4,
        "glow_intensity": 0.6,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 0.82,
    },
    
    # =========================================================================
    # SOFT BLOBS (Organic shapes - TRAILS for dreamy flow)
    # =========================================================================
    
    "soft_blobs": {
        "name": "Soft Blobs",
        "description": "Dreamy organic flow",
        
        "spawn_per_beat": 15,
        "max_points": 60,
        
        "life_frames": 36,
        "trail_length": 22,  # Trails for dreamy effect
        "trail_fade": True,
        
        "shape": "circle",
        "point_size": 14,
        "trace_thickness": 8,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "soft_pastel",
        "blur_radius": 16,
        "glow_intensity": 0.4,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 0.85,
    },
    
    # =========================================================================
    # CODENET OVERLAY (Feature network with Delaunay mesh + labels)
    # =========================================================================
    
    "codenet_overlay": {
        "name": "CodeNet",
        "description": "Feature network with labeled nodes",
        
        "spawn_per_beat": 0,
        "max_points": 80,  # Max feature points to detect
        
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        
        # CodeNet specific
        "text_mode": "codenet_overlay",
        "connection_max_dist": 150,
        "node_radius": 4,
        "label_font_scale": 0.28,
        "blend_alpha": 0.85,
    },
    
    # =========================================================================
    # CODE SHADOW (ASCII/Matrix density effect)
    # =========================================================================
    
    "code_shadow": {
        "name": "CodeShadow",
        "description": "ASCII code forming the image",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        
        # CodeShadow specific
        "text_mode": "code_shadow",
        "cell_size": 8,
        "char_palette": " .·:;=+*#@",
        "color_dark": (0, 0, 140),      # Deep red BGR
        "color_bright": (0, 200, 0),    # Green BGR
        "threshold_split": 0.45,
    },
    
    # =========================================================================
    # BINARY BLOOM (0/1 digits on solid color background)
    # =========================================================================
    
    "binary_bloom": {
        "name": "Binary Bloom",
        "description": "0/1 digits forming the subject",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        
        # Binary Bloom specific
        "text_mode": "binary_bloom",
        "bg_color": (160, 40, 0),         # Deep Azure Blue (BGR)
        "digit_color": (255, 255, 255),   # White
        "edge_color": (255, 255, 255),    # Bright white edges
        "accent_color": (200, 50, 255),   # Bright Magenta
        "grid_step": 8,                   # Denser grid
        "edge_grid_step": 5,              # Very dense edges
        "accent_ratio": 0.08,
        "binary_font_scale": 0.35,
        "edge_font_scale": 0.40,
    },
    
    # =========================================================================
    # SIGNAL FEEDBACK (CRT/VHS glitch with noise warping and feedback trails)
    # =========================================================================
    
    "signal_feedback": {
        "name": "Signal Feedback",
        "description": "CRT glitch with noise warping and feedback trails",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        
        # Signal Feedback specific
        "text_mode": "signal_feedback",
        "feedback_decay": 0.88,           # Trail persistence (0.8-0.95)
        "distortion_amp": 8.0,            # Warp intensity
        "chroma_shift": 3,                # RGB channel offset (pixels)
        "scanline_intensity": 0.15,       # Scanline darkness
        "noise_scale": 0.02,              # How fast noise evolves
    },

    # =========================================================================
    # SIGNAL BLOOM (Lava-red distortion)
    # =========================================================================

    "signal_bloom": {
        "name": "Signal Bloom",
        "description": "Radioactive lava-red distortion",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        
        # Signal Bloom specific
        "text_mode": "signal_bloom",
        "bloom_threshold": 60,
        "glow_intensity": 0.8,
    },

    # =========================================================================
    # VECTOR SIGNAL (Green connected lines)
    # =========================================================================

    "glyph_trace": {
        "name": "Glyph Trace",
        "description": "ASCII ink renderer",
        
        "spawn_per_beat": 0,
        "max_points": 0,
        
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        
        "color_mode": "void",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        
        "darken_factor": 1.0,
        "text_mode": "glyph_trace",
    },

    # =========================================================================
    # SLIT SCAN (time displacement - each row from a different moment)
    # =========================================================================

    "slit_scan": {
        "name": "Slit Scan",
        "description": "Time-warp smear of motion",

        "spawn_per_beat": 0,
        "max_points": 0,

        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,

        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,

        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,

        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,

        "darken_factor": 1.0,

        # Slit Scan specific
        "text_mode": "slit_scan",
        "scan_frames": 24,       # depth of the time buffer (rows span this many frames)
    },

    # =========================================================================
    # CHROMATIC GHOST (RGB time-delay motion trails)
    # =========================================================================

    "chromatic_ghost": {
        "name": "Chromatic Ghost",
        "description": "Rainbow motion trails",

        "spawn_per_beat": 0,
        "max_points": 0,

        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,

        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,

        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,

        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,

        "darken_factor": 1.0,

        # Chromatic Ghost specific
        "text_mode": "chromatic_ghost",
        "ghost_frames": 10,
        "ghost_saturation": 1.4,
    },

    # =========================================================================
    # CRYSTALLIZE (low-poly Delaunay triangulation mosaic)
    # =========================================================================

    "crystallize": {
        "name": "Crystallize",
        "description": "Low-poly mosaic",

        "spawn_per_beat": 0,
        "max_points": 0,

        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,

        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,

        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,

        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,

        "darken_factor": 1.0,

        # Crystallize specific
        "text_mode": "crystallize",
        "cells": 600,
        "facet_edges": True,
    },

    # =========================================================================
    # HALFTONE (color dot pop-art)
    # =========================================================================

    "halftone": {
        "name": "Halftone",
        "description": "Color dot pop-art",

        "spawn_per_beat": 0,
        "max_points": 0,

        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,

        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,

        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,

        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,

        "darken_factor": 1.0,

        # Halftone specific (black dots on white)
        "text_mode": "halftone",
        "dot_spacing": 8,
        "dot_gamma": 0.9,
        "dot_contrast": 1.25,
    },

    # =========================================================================
    # LIGHT TRAILS (long-exposure glowing motion trails)
    # =========================================================================

    "light_trails": {
        "name": "Light Trails",
        "description": "Long-exposure glow",

        "spawn_per_beat": 0,
        "max_points": 0,

        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,

        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,

        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,

        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,

        "darken_factor": 1.0,

        # Light Trails specific
        "text_mode": "light_trails",
        "trail_decay": 0.93,
        "bright_pct": 85,        # only the brightest ~15% of pixels paint trails
        "bright_thresh": 50,     # floor so dark scenes still need real highlights
        "trail_boost": 1.3,
    },

    # =========================================================================
    # INK (black pen-and-ink sketch on white paper)
    # =========================================================================

    "ink": {
        "name": "Ink",
        "description": "Pen sketch on white",

        "spawn_per_beat": 0,
        "max_points": 0,

        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,

        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,

        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,

        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,

        "darken_factor": 1.0,

        # Ink specific
        "text_mode": "ink",
        "ink_hatch": 7,
    },

    # =========================================================================
    # KALEIDOSCOPE (radial mirror mandala)
    # =========================================================================

    "kaleidoscope": {
        "name": "Kaleidoscope",
        "description": "Rotating mirror mandala",

        "spawn_per_beat": 0,
        "max_points": 0,

        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,

        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,

        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,

        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,

        "darken_factor": 1.0,

        # Kaleidoscope specific
        "text_mode": "kaleidoscope",
        "kaleido_segments": 8,
        "kaleido_spin": 1.5,
    },

    # =========================================================================
    # TV STATIC (subject isolation -> broadcast static on the subject only)
    # =========================================================================

    "tv_static": {
        "name": "TV Static",
        "description": "Subject dissolves into dead signal",

        "spawn_per_beat": 0,
        "max_points": 0,

        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,

        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,

        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,

        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,

        "darken_factor": 1.0,

        # TV Static specific
        "text_mode": "tv_static",
        "static_block": 2,       # noise chunkiness (px)
        "static_color": 0.35,    # 0 = gray static, 1 = full RGB
    },

    # =========================================================================
    # ASCII CORE (high-detail white ASCII on black)
    # =========================================================================

    "ascii_core": {
        "name": "ASCII Core",
        "description": "White code on black",

        "spawn_per_beat": 0,
        "max_points": 0,

        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,

        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,

        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,

        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,

        "darken_factor": 1.0,

        # ASCII Core specific
        "text_mode": "ascii_core",
        "ascii_cell": 7,                              # smaller = more detail
        "ascii_ramp": " .`:-=+ic*tLCG#%@",
        "ascii_gamma": 0.85,
    },

    # =========================================================================
    # NEON GLOW (flowing rainbow neon outline)
    # =========================================================================

    "neon_glow": {
        "name": "Neon Glow",
        "description": "Flowing rainbow neon outline",

        "spawn_per_beat": 0,
        "max_points": 0,

        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,

        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,

        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,

        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,

        "darken_factor": 1.0,

        # Neon Glow specific
        "text_mode": "neon_glow",
        "neon_speed": 2.0,
        "neon_thickness": 2,
    },

    # =========================================================================
    # POINT CLOUD (TouchDesigner-style 3D dotted scan, black & white)
    # =========================================================================

    "point_cloud": {
        "name": "Point Cloud",
        "description": "3D dotted scan (B&W)",

        "spawn_per_beat": 0,
        "max_points": 0,

        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,

        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,

        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,

        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,

        "darken_factor": 1.0,

        # Point Cloud specific
        "audio_reactive": True,  # cloud pulses/expands/blasts with the music
        "text_mode": "point_cloud",
        "pc_step": 2,            # horizontal grid spacing (smaller = denser)
        "pc_row": 3,             # vertical row spacing (taller = scan rows)
        "pc_min_bright": 22,     # skip points darker than this
        "pc_density_gamma": 1.25, # how hard density falls off in shadow (detail)
        "pc_depth": 85.0,        # brightness -> depth amount
        "pc_pop": 8.0,           # upward relief from brightness
        "pc_noise": 1.6,         # animated jitter amplitude
        "pc_yaw": 0.28,          # rotation sweep (radians)
        "pc_float": 10.0,        # floating-gravity buoyancy amount
        "pc_ripple": 26.0,       # water-ripple displacement on movement
        "pc_dot": 2,             # dot size (square, in px)
    },

    # =========================================================================
    # BLACKTONE (white halftone dots on black)
    # =========================================================================

    "blacktone": {
        "name": "Blacktone",
        "description": "White dots on black",

        "spawn_per_beat": 0,
        "max_points": 0,
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        "darken_factor": 1.0,

        # Blacktone specific
        "text_mode": "blacktone",
        "dot_spacing": 8,
        "dot_gamma": 0.85,
        "dot_contrast": 1.3,
    },

    # =========================================================================
    # CURSOR CLOUD (subject built from tiny white pixel cursors)
    # =========================================================================

    "cursor_cloud": {
        "name": "Cursor Cloud",
        "description": "Built from pixel cursors",

        "audio_reactive": True,
        "spawn_per_beat": 0,
        "max_points": 0,
        "life_frames": 1,
        "trail_length": 0,
        "trail_fade": False,
        "shape": "none",
        "point_size": 0,
        "trace_thickness": 0,
        "connect_points": False,
        "max_connect_distance": 0,
        "connection_thickness": 0,
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        "darken_factor": 1.0,

        # Cursor Cloud specific
        "text_mode": "cursor_cloud",
        "cur_cell": 11,          # smaller cell = far more cursors / more detail
        "cur_density_gamma": 1.25,
        "cur_min_bright": 22,
    },
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# =============================================================================
# ALTER
# =============================================================================
#
# Every public effect gives the visitor exactly ONE number to move. For the
# character fields that number lives in the browser; for the effects rendered
# here it lives in a preset key, and this is the table that says which one.
#
# The browser sends an abstract multiplier around 1.0 — it does not know what
# `cells` or `ghost_frames` are, and should not. The name the visitor reads
# ("fracture", "delay", "edge depth") is authored in the effect registry, next
# to the perception it belongs to.
#
# (key, floor, ceiling, type)
ALTER_KEY: dict[str, tuple[str, float, float, type]] = {
    "contour_trace": ("edge_sensitivity", 0.3, 3.0, float),
    "crystallize": ("cells", 120, 1800, int),
    "chromatic_ghost": ("ghost_frames", 3, 34, int),
}


def apply_alter(preset: dict[str, Any], preset_name: str, alter: float) -> dict[str, Any]:
    """Scale the one authored quantity. Nothing else about the preset moves."""
    spec = ALTER_KEY.get(preset_name)
    if spec is None or alter == 1.0:
        return preset
    key, lo, hi, cast = spec
    base = float(preset.get(key, 1.0))
    out = dict(preset)
    out[key] = cast(max(lo, min(hi, base * float(alter))))
    return out


def get_preset(name: str, strict: bool = False) -> dict[str, Any]:
    """
    Get a preset by name.
    
    Args:
        name: Preset ID (e.g., "binary_bloom", "motion_trace")
        strict: If True, raise KeyError for unknown presets instead of fallback
    
    Returns:
        Preset configuration dict
    
    Raises:
        KeyError: If strict=True and preset not found
    """
    if name in PRESETS:
        return PRESETS[name]
    
    if strict:
        raise KeyError(f"Unknown preset '{name}'. Available: {list(PRESETS.keys())}")
    
    print(f"[presets] WARNING: Unknown preset '{name}', falling back to blob_track")
    return PRESETS["blob_track"]


def get_preset_colors(preset: dict[str, Any]) -> dict[str, tuple[int, int, int]]:
    """Get the color palette for a preset."""
    color_mode = preset.get("color_mode", "clean_white")
    return COLOR_PALETTES.get(color_mode, COLOR_PALETTES["clean_white"])


def list_presets() -> list[dict[str, str]]:
    """List all available presets with metadata."""
    return [
        {
            "id": key,
            "name": preset["name"],
            "description": preset["description"],
        }
        for key, preset in PRESETS.items()
    ]


def validate_preset(preset: dict[str, Any]) -> dict[str, Any]:
    """Validate and fill in defaults for a preset config."""
    defaults = {
        "spawn_per_beat": 30,
        "max_points": 150,
        "life_frames": 30,
        "trail_length": 25,
        "trail_fade": True,
        "shape": "circle",
        "point_size": 5,
        "trace_thickness": 1,
        "connect_points": False,
        "max_connect_distance": 100,
        "connection_thickness": 1,
        "color_mode": "clean_white",
        "blur_radius": 0,
        "glow_intensity": 0,
        "scanlines": False,
        "high_contrast_bw": False,
        "use_colormap": False,
        "darken_factor": 0.9,
    }
    
    result = defaults.copy()
    result.update(preset)
    return result
