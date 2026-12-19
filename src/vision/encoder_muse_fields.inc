    // Muse Glimmer's vision tower (projector muse_glimmerv): a picture on whole 28-pixel cells, 50 layers of 1536 wide,
    // 16 heads of 96, 32 x 32-patch windows, 2D axial RoPE, a 32 x 32 position table, pixel shuffle 2, a 2-layer GELU
    // adapter and a weightless RMS norm.
    bool muse = false;
    int muse_patch = 14, muse_temporal = 2, muse_pos_rows = 1024, muse_win = 32;
    bool muse_use_ij = false;
    int muse_video_pool = 1;
    float muse_perception_eps = 1e-5f;
    std::vector<uint8_t> muse_window;
    size_t o_mprew = 0, o_mpreb = 0, o_mfc1 = 0, o_mfc2 = 0, o_mproj = 0;
    float *mprew = nullptr, *mpreb = nullptr;
    __nv_bfloat16 *mfc1 = nullptr, *mfc2 = nullptr, *mproj = nullptr;
