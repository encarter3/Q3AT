using UnityEngine;
using System.Text;
using System.Collections.Generic;

// Meta XR (MRUK) - Passthrough Camera Access
// If this "using" fails, remove it and change the field type to Meta.XR.PassthroughCameraAccess.
using Meta.XR;

// Enox OpenCV for Unity
using OpenCVForUnity.CoreModule;
using OpenCVForUnity.UnityUtils;
using OpenCVForUnity.ImgprocModule;
using OpenCVForUnity.ObjdetectModule;

public class ArucoDetectorBridge : MonoBehaviour
{
    [Header("Input (PCA writes into this material property)")]
    [SerializeField] private Material pcaTargetMaterial;
    [SerializeField] private string texturePropertyName = "_BaseMap";

    [Header("Copy Settings")]
    [Range(1, 8)]
    [SerializeField] private int downscale = 2;

    [Header("CPU Preview (optional)")]
    [SerializeField] private Renderer cpuPreviewRenderer;
    [SerializeField] private string cpuPreviewTextureProperty = "_BaseMap";
    [SerializeField] private bool showGrayscaleOnCpuQuad = false; // false recommended for seeing overlays

    [Header("Debug HUD (optional)")]
    [SerializeField] private TextMesh debugHudText;
    [SerializeField] private float hudUpdateHz = 5f;

    [Header("ArUco Detection")]
    [SerializeField] private bool enableAruco = true;
    [SerializeField] private int dictionaryId = Objdetect.DICT_4X4_50;

    [Tooltip("Draw detected markers onto the output image (green outlines).")]
    [SerializeField] private bool drawDetectedMarkers = true;

    [Header("PCA Intrinsics (print to HUD)")]
    [SerializeField] private PassthroughCameraAccess pca; // Drag Passthrough Camera Access (Script) here
    [SerializeField] private bool showPcaOnHud = true;

    // ----------------------------
    // Public outputs for Pose script (read-only)
    // ----------------------------
    public int MatWidth => lastW;
    public int MatHeight => lastH;
    public Texture2D CpuTexture => cpuTex;

    // Detection outputs (valid until next Update)
    public int DetectedCount => detectedCount;
    public string IdsText => idsText;
    public Mat IdsMat => ids;               // Mat of IDs (Nx1)
    public List<Mat> Corners => corners;    // List of 1x4 CV_32FC2 mats (TL,TR,BR,BL)
    public bool HasDetections => detectedCount > 0;

    // Timings
    public float ReadbackMs => readbackMs;
    public float ToMatMs => toMatMs;
    public float CvMs => cvMs;
    public float DetectMs => detectMs;

    // ----------------------------
    // Simple query API for other scripts (Raycaster, etc.)
    // Coordinates are in DETECTION MAT pixels (MatWidth x MatHeight).
    // ----------------------------
    public bool TryGetMarkerCenterPx(int targetId, out Vector2 centerPx)
    {
        centerPx = Vector2.zero;

        if (!HasDetections || ids == null || corners == null || detectedCount <= 0)
            return false;

        // Read ids into managed array
        int n = detectedCount;
        int[] idVals = new int[n];
        ids.get(0, 0, idVals);

        // Find the index of the requested ID
        int idx = -1;
        for (int i = 0; i < n; i++)
        {
            if (idVals[i] == targetId)
            {
                idx = i;
                break;
            }
        }
        if (idx < 0) return false;

        // corners[idx] is a 1x4 CV_32FC2 mat: (TL, TR, BR, BL)
        // It contains 8 floats: x0,y0,x1,y1,x2,y2,x3,y3
        var c = corners[idx];
        if (c == null || c.empty()) return false;

        float[] pts = new float[8];
        c.get(0, 0, pts);

        float cx = (pts[0] + pts[2] + pts[4] + pts[6]) * 0.25f;
        float cy = (pts[1] + pts[3] + pts[5] + pts[7]) * 0.25f;

        centerPx = new Vector2(cx, cy);
        return true;
    }

    public void GetFrameSize(out int w, out int h)
    {
        w = lastW;
        h = lastH;
    }


    // ----------------------------
    // Internal state
    // ----------------------------
    private Texture srcTexture;
    private RenderTexture rt;
    private Texture2D cpuTex;

    // OpenCV mats
    private Mat rgbaMat;      // CV_8UC4 (from Unity)
    private Mat bgrMat;       // CV_8UC3 (for drawDetectedMarkers)
    private Mat grayMat;      // CV_8UC1
    private Mat outRgbaMat;   // CV_8UC4 (for Unity display)

    // ArUco objects/buffers
    private OpenCVForUnity.ObjdetectModule.Dictionary arucoDict;
    private DetectorParameters detectorParams;
    private RefineParameters refineParams;
    private ArucoDetector arucoDetector;

    private Mat ids;
    private List<Mat> corners;
    private List<Mat> rejectedCorners;

    private int lastW = -1, lastH = -1;

    // Stats
    private long frameCount = 0;
    private float fpsSmoothed = 0f;
    private float readbackMs = 0f;
    private float toMatMs = 0f;
    private float cvMs = 0f;
    private float detectMs = 0f;
    private int detectedCount = 0;
    private string idsText = "";
    private float hudTimer = 0f;

    private readonly StringBuilder sb = new StringBuilder(1024);

    void OnDisable() => Cleanup();

    private void Cleanup()
    {
        if (rt != null) { rt.Release(); Destroy(rt); rt = null; }
        if (cpuTex != null) { Destroy(cpuTex); cpuTex = null; }

        if (rgbaMat != null) { rgbaMat.Dispose(); rgbaMat = null; }
        if (bgrMat != null) { bgrMat.Dispose(); bgrMat = null; }
        if (grayMat != null) { grayMat.Dispose(); grayMat = null; }
        if (outRgbaMat != null) { outRgbaMat.Dispose(); outRgbaMat = null; }

        if (ids != null) { ids.Dispose(); ids = null; }

        if (rejectedCorners != null)
        {
            foreach (var m in rejectedCorners) m.Dispose();
            rejectedCorners.Clear();
        }

        if (corners != null)
        {
            foreach (var m in corners) m.Dispose();
            corners.Clear();
        }

        if (arucoDetector != null) { arucoDetector.Dispose(); arucoDetector = null; }
        if (arucoDict != null) { arucoDict.Dispose(); arucoDict = null; }
        if (detectorParams != null) { detectorParams.Dispose(); detectorParams = null; }
        if (refineParams != null) { refineParams.Dispose(); refineParams = null; }

        lastW = lastH = -1;

        detectedCount = 0;
        idsText = "";
    }

    void Update()
    {
        // FPS smoothing
        float dt = Time.unscaledDeltaTime;
        if (dt > 0.0001f)
        {
            float fps = 1f / dt;
            fpsSmoothed = (fpsSmoothed <= 0f) ? fps : Mathf.Lerp(fpsSmoothed, fps, 0.05f);
        }

        if (pcaTargetMaterial == null) return;

        srcTexture = pcaTargetMaterial.GetTexture(texturePropertyName);
        if (srcTexture == null) return;

        int srcW = srcTexture.width;
        int srcH = srcTexture.height;

        int w = Mathf.Max(1, srcW / downscale);
        int h = Mathf.Max(1, srcH / downscale);

        if (w != lastW || h != lastH || rt == null || cpuTex == null || rgbaMat == null)
            Allocate(w, h);

        // --- GPU copy + ReadPixels timing ---
        float t0 = Time.realtimeSinceStartup;

        Graphics.Blit(srcTexture, rt);

        var prev = RenderTexture.active;
        RenderTexture.active = rt;

        // Explicit UnityEngine.Rect to avoid ambiguity with OpenCV Rect
        cpuTex.ReadPixels(new UnityEngine.Rect(0, 0, w, h), 0, 0, false);
        cpuTex.Apply(false, false);

        RenderTexture.active = prev;

        float t1 = Time.realtimeSinceStartup;
        readbackMs = (t1 - t0) * 1000f;

        // --- Texture2D -> OpenCV Mat timing ---
        float t2 = Time.realtimeSinceStartup;
        Utils.texture2DToMat(cpuTex, rgbaMat);
        float t3 = Time.realtimeSinceStartup;
        toMatMs = (t3 - t2) * 1000f;

        // --- Convert for detection ---
        float t4 = Time.realtimeSinceStartup;

        Imgproc.cvtColor(rgbaMat, bgrMat, Imgproc.COLOR_RGBA2BGR);
        Imgproc.cvtColor(bgrMat, grayMat, Imgproc.COLOR_BGR2GRAY);

        float t5 = Time.realtimeSinceStartup;
        cvMs = (t5 - t4) * 1000f;

        // --- Detect + draw ---
        if (enableAruco && arucoDetector != null)
        {
            float td0 = Time.realtimeSinceStartup;

            // Clear previous per-frame mats
            foreach (var m in corners) m.Dispose();
            corners.Clear();
            foreach (var m in rejectedCorners) m.Dispose();
            rejectedCorners.Clear();
            ids.release();

            arucoDetector.detectMarkers(grayMat, corners, ids, rejectedCorners);

            detectedCount = (ids != null) ? (int)ids.total() : 0;

            if (detectedCount > 0)
            {
                int[] idVals = new int[detectedCount];
                ids.get(0, 0, idVals);
                idsText = string.Join(",", idVals);

                if (drawDetectedMarkers)
                    Objdetect.drawDetectedMarkers(bgrMat, corners, ids, new Scalar(0, 255, 0));
            }
            else
            {
                idsText = "";
            }

            float td1 = Time.realtimeSinceStartup;
            detectMs = (td1 - td0) * 1000f;
        }
        else
        {
            detectedCount = 0;
            detectMs = 0f;
            idsText = "";
        }

        // --- Choose output display ---
        if (showGrayscaleOnCpuQuad)
        {
            Imgproc.cvtColor(grayMat, outRgbaMat, Imgproc.COLOR_GRAY2RGBA);
        }
        else
        {
            Imgproc.cvtColor(bgrMat, outRgbaMat, Imgproc.COLOR_BGR2RGBA);
        }

        // Push output back to Unity texture (cpuTex becomes annotated)
        Utils.matToTexture2D(outRgbaMat, cpuTex);

        // CPU preview quad (optional)
        if (cpuPreviewRenderer != null)
            cpuPreviewRenderer.material.SetTexture(cpuPreviewTextureProperty, cpuTex);

        frameCount++;

        // HUD update (throttled)
        if (debugHudText != null && hudUpdateHz > 0f)
        {
            hudTimer += Time.unscaledDeltaTime;
            float period = 1f / hudUpdateHz;
            if (hudTimer >= period)
            {
                hudTimer = 0f;
                BuildHudText(srcW, srcH, w, h);
            }
        }
    }

    private void Allocate(int w, int h)
    {
        Cleanup();

        rt = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32);
        rt.wrapMode = TextureWrapMode.Clamp;
        rt.filterMode = FilterMode.Bilinear;
        rt.Create();

        cpuTex = new Texture2D(w, h, TextureFormat.RGBA32, false, false);
        cpuTex.wrapMode = TextureWrapMode.Clamp;
        cpuTex.filterMode = FilterMode.Bilinear;

        rgbaMat = new Mat(h, w, CvType.CV_8UC4);
        bgrMat = new Mat(h, w, CvType.CV_8UC3);
        grayMat = new Mat(h, w, CvType.CV_8UC1);
        outRgbaMat = new Mat(h, w, CvType.CV_8UC4);

        if (enableAruco)
        {
            arucoDict = Objdetect.getPredefinedDictionary(dictionaryId);

            detectorParams = new DetectorParameters();
            detectorParams.set_useAruco3Detection(true);
            detectorParams.set_cornerRefinementMethod(Objdetect.CORNER_REFINE_SUBPIX);

            refineParams = new RefineParameters(10f, 3f, true);

            arucoDetector = new ArucoDetector(arucoDict, detectorParams, refineParams);

            ids = new Mat();
            corners = new List<Mat>();
            rejectedCorners = new List<Mat>();
        }

        lastW = w;
        lastH = h;

        Debug.Log($"ArucoDetectorBridge allocated: {w}x{h} (downscale={downscale})");
    }

    private void BuildHudText(int srcW, int srcH, int matW, int matH)
    {
        sb.Length = 0;
        sb.AppendLine("ArucoDetectorBridge");
        sb.Append("Frames: ").Append(frameCount).AppendLine();
        sb.Append("Src: ").Append(srcW).Append(" x ").Append(srcH).AppendLine();
        sb.Append("Mat: ").Append(matW).Append(" x ").Append(matH).Append("  (downscale=").Append(downscale).AppendLine();

        sb.Append("Readback: ").Append(readbackMs.ToString("F2")).Append(" ms").AppendLine();
        sb.Append("ToMat: ").Append(toMatMs.ToString("F2")).Append(" ms").AppendLine();
        sb.Append("CV: ").Append(cvMs.ToString("F2")).Append(" ms").AppendLine();

        sb.Append("Aruco: ").Append(detectedCount).Append("  (").Append(detectMs.ToString("F2")).Append(" ms)");
        if (detectedCount > 0) sb.Append("  IDs: ").Append(idsText);
        sb.AppendLine();

        sb.Append("FPS: ").Append(fpsSmoothed.ToString("F1")).AppendLine();

        AppendPcaInfoToHud(sb, matW, matH);

        debugHudText.text = sb.ToString();
    }

    private void AppendPcaInfoToHud(StringBuilder sb, int matW, int matH)
    {
        if (!showPcaOnHud) return;

        sb.AppendLine();
        sb.AppendLine("PCA Intrinsics:");

        if (pca == null)
        {
            sb.AppendLine("  PCA: (not assigned)");
            return;
        }

        sb.Append("  Playing: ").Append(pca.IsPlaying ? "Y" : "N");
        sb.Append("  UpdatedThisFrame: ").Append(pca.IsUpdatedThisFrame ? "Y" : "N");
        sb.AppendLine();

        if (!pca.IsPlaying)
        {
            sb.AppendLine("  PCA: waiting for first camera frame...");
            return;
        }

        var req = pca.RequestedResolution;
        var cur = pca.CurrentResolution;
        var intr = pca.Intrinsics;

        sb.Append("  Cam: ").Append(pca.CameraPosition);
        sb.Append("  Req: ").Append(req.x).Append("x").Append(req.y);
        sb.Append("  Cur: ").Append(cur.x).Append("x").Append(cur.y);
        sb.AppendLine();

        sb.Append("  fx,fy: ").Append(intr.FocalLength.x.ToString("F3")).Append(", ")
          .Append(intr.FocalLength.y.ToString("F3"))
          .Append("   cx,cy: ").Append(intr.PrincipalPoint.x.ToString("F3")).Append(", ")
          .Append(intr.PrincipalPoint.y.ToString("F3"))
          .AppendLine();

        sb.Append("  SensorRes: ").Append(intr.SensorResolution.x).Append("x").Append(intr.SensorResolution.y)
          .AppendLine();

        // Scale intrinsics from CurrentResolution -> Mat size
        float sx = (cur.x > 0) ? (float)matW / cur.x : 1f;
        float sy = (cur.y > 0) ? (float)matH / cur.y : 1f;

        float fxS = intr.FocalLength.x * sx;
        float fyS = intr.FocalLength.y * sy;
        float cxS = intr.PrincipalPoint.x * sx;
        float cyS = intr.PrincipalPoint.y * sy;

        sb.Append("  Scale(Mat/Cur): ").Append(sx.ToString("F4")).Append(", ").Append(sy.ToString("F4"))
          .AppendLine();

        sb.Append("  fx',fy': ").Append(fxS.ToString("F3")).Append(", ").Append(fyS.ToString("F3"))
          .Append("   cx',cy': ").Append(cxS.ToString("F3")).Append(", ").Append(cyS.ToString("F3"))
          .AppendLine();

        Pose lo = intr.LensOffset;
        sb.Append("  LensOffset pos: (")
          .Append(lo.position.x.ToString("F4")).Append(", ")
          .Append(lo.position.y.ToString("F4")).Append(", ")
          .Append(lo.position.z.ToString("F4")).Append(")")
          .AppendLine();
    }
}
