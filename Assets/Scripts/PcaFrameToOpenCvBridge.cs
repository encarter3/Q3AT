using UnityEngine;
using System.Text;
using System.Collections.Generic;

// Meta XR (MRUK) - Passthrough Camera Access
using Meta.XR;

// Enox OpenCV for Unity
using OpenCVForUnity.CoreModule;
using OpenCVForUnity.UnityUtils;
using OpenCVForUnity.ImgprocModule;
using OpenCVForUnity.ObjdetectModule;
using OpenCVForUnity.Calib3dModule;

public class PcaFrameToOpenCvBridge : MonoBehaviour
{
    [Header("Input (PCA writes into this material property)")]
    [SerializeField] private Material pcaTargetMaterial;
    [SerializeField] private string texturePropertyName = "_BaseMap";

    [Header("CPU Preview (optional)")]
    [SerializeField] private Renderer cpuPreviewRenderer;
    [SerializeField] private string cpuPreviewTextureProperty = "_BaseMap";
    [SerializeField] private bool showGrayscaleOnCpuQuad = false; // recommended false for seeing overlays

    [Header("Debug HUD (optional)")]
    [SerializeField] private TextMesh debugHudText;
    [SerializeField] private float hudUpdateHz = 5f;

    [Header("Copy Settings")]
    [Range(1, 8)]
    [SerializeField] private int downscale = 2;

    [Header("ArUco Detection")]
    [SerializeField] private bool enableAruco = true;
    [SerializeField] private int dictionaryId = Objdetect.DICT_4X4_50;

    [Header("Pose Estimation (solvePnP)")]
    [SerializeField] private bool enablePose = true;
    [Tooltip("If >= 0, only estimate pose for this marker id. If < 0, use the first detected marker.")]
    [SerializeField] private int poseTargetId = 6;

    [Tooltip("Physical marker side length in meters (e.g., 0.10 for 10cm).")]
    [SerializeField] private float markerLengthMeters = 0.10f;

    public enum MarkerOrigin
    {
        Center,
        BottomLeft
    }

    [Tooltip("Defines marker coordinate origin used for solvePnP object points.")]
    [SerializeField] private MarkerOrigin markerOrigin = MarkerOrigin.Center;

    [Tooltip("Reject pose results if tvec.z is <= 0 (OpenCV camera coords).")]
    [SerializeField] private bool rejectNegativeZ = true;

    [Tooltip("Minimum marker area in pixels (after downscale) to accept pose.")]
    [SerializeField] private float minMarkerAreaPx = 500f;

    [Tooltip("Require N consecutive 'seen' frames before marking pose stable.")]
    [SerializeField] private int stableFramesRequired = 6;

    [Header("Pose Placement")]
    [SerializeField] private Transform tagAxisGizmo;              // Your TagAxisGizmo root transform
    [SerializeField] private bool hideGizmoWhenNotStable = true;

    [Tooltip("Optional override for pose origin (e.g., LeftPcaOrigin). If null, uses this GameObject's transform.")]
    [SerializeField] private Transform poseOriginOverride;

    [Tooltip("Manual offset applied in camera coordinates (Unity camera coords: x right, y up, z forward).")]
    [SerializeField] private Vector3 poseOffsetMeters = Vector3.zero;

    [Header("Pose Orientation Policy")]
    [Tooltip("If true, force the marker +Z (blue) axis to point away from the camera.")]
    [SerializeField] private bool enforceBlueAwayFromCamera = true;

    [Tooltip("Hysteresis band for normal enforcement dot test.")]
    [Range(0.0f, 0.5f)]
    [SerializeField] private float normalDotHysteresis = 0.10f;

    [Header("Tuning Controls (optional, Quest controllers)")]
    [SerializeField] private bool enableTuningControls = true;
    [SerializeField] private float tuneMetersPerSecond = 0.10f;
    [SerializeField] private float stickDeadzone = 0.15f;
    [SerializeField] private bool allowResetOffsetWithPrimaryButton = true;

    [Header("Camera Intrinsics (current)")]
    [Tooltip("If assigned, prints PCA intrinsics to the HUD (and can be used later to build camera matrix).")]
    [SerializeField] private PassthroughCameraAccess pca;
    [SerializeField] private bool showPcaOnHud = true;

    [Header("Camera Matrix Used For solvePnP (currently hardcoded baseline)")]
    [Tooltip("Takashi-style baseline intrinsics measured at 1280x720. Will be scaled to the current Mat size.")]
    [SerializeField] private float takashi_fx = 711.111f;
    [SerializeField] private float takashi_fy = 711.111f;
    [SerializeField] private float takashi_cx = 640.0f;
    [SerializeField] private float takashi_cy = 360.0f;
    [SerializeField] private int takashi_baseW = 1280;
    [SerializeField] private int takashi_baseH = 720;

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

    // Pose
    private Mat cameraMatrix;         // 3x3
    private MatOfDouble distCoeffs;   // 1x5 (zeros)
    private Mat rvecPose;
    private Mat tvecPose;
    private Mat rotMat;

    // Pose results
    private bool poseSeen = false;
    private bool poseStable = false;
    private int stableCount = 0;
    private int poseId = -1;
    private Vector3 posCam = Vector3.zero;     // Unity camera coords (x right, y up, z forward)
    private Quaternion rotCam = Quaternion.identity;

    // Normal flip state (hysteresis)
    private bool normalFlipState = false;

    // Dimensions
    private int lastW = -1, lastH = -1;

    // Stats
    private long frameCount = 0;
    private float fpsSmoothed = 0f;
    private float readbackMs = 0f;
    private float toMatMs = 0f;
    private float cvMs = 0f;
    private float detectMs = 0f;
    private float poseMs = 0f;
    private int detectedCount = 0;
    private string idsText = "";
    private float hudTimer = 0f;

    private readonly StringBuilder sb = new StringBuilder(1024);

    // XR input devices (for tuning)
    private UnityEngine.XR.InputDevice leftDev;
    private UnityEngine.XR.InputDevice rightDev;

    void OnEnable()
    {
        CacheInputDevices();
    }

    void OnDisable()
    {
        Cleanup();
    }

    private void CacheInputDevices()
    {
        // We intentionally keep this lightweight and re-check if devices become invalid.
        var leftChars = UnityEngine.XR.InputDeviceCharacteristics.HeldInHand |
                        UnityEngine.XR.InputDeviceCharacteristics.Controller |
                        UnityEngine.XR.InputDeviceCharacteristics.Left;

        var rightChars = UnityEngine.XR.InputDeviceCharacteristics.HeldInHand |
                         UnityEngine.XR.InputDeviceCharacteristics.Controller |
                         UnityEngine.XR.InputDeviceCharacteristics.Right;

        var devices = new List<UnityEngine.XR.InputDevice>();
        UnityEngine.XR.InputDevices.GetDevicesWithCharacteristics(leftChars, devices);
        if (devices.Count > 0) leftDev = devices[0];

        devices.Clear();
        UnityEngine.XR.InputDevices.GetDevicesWithCharacteristics(rightChars, devices);
        if (devices.Count > 0) rightDev = devices[0];
    }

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

        if (cameraMatrix != null) { cameraMatrix.Dispose(); cameraMatrix = null; }
        if (distCoeffs != null) { distCoeffs.Dispose(); distCoeffs = null; }
        if (rvecPose != null) { rvecPose.Dispose(); rvecPose = null; }
        if (tvecPose != null) { tvecPose.Dispose(); tvecPose = null; }
        if (rotMat != null) { rotMat.Dispose(); rotMat = null; }

        lastW = lastH = -1;

        poseSeen = false;
        poseStable = false;
        stableCount = 0;
        poseId = -1;
        posCam = Vector3.zero;
        rotCam = Quaternion.identity;
        normalFlipState = false;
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
        {
            Allocate(w, h);
        }

        // GPU copy + ReadPixels timing
        float t0 = Time.realtimeSinceStartup;

        Graphics.Blit(srcTexture, rt);

        var prev = RenderTexture.active;
        RenderTexture.active = rt;

        cpuTex.ReadPixels(new UnityEngine.Rect(0, 0, w, h), 0, 0, false);
        cpuTex.Apply(false, false);

        RenderTexture.active = prev;

        float t1 = Time.realtimeSinceStartup;
        readbackMs = (t1 - t0) * 1000f;

        // Texture2D -> OpenCV Mat timing
        float t2 = Time.realtimeSinceStartup;
        Utils.texture2DToMat(cpuTex, rgbaMat);
        float t3 = Time.realtimeSinceStartup;
        toMatMs = (t3 - t2) * 1000f;

        // Convert to BGR and gray for detection
        float t4 = Time.realtimeSinceStartup;

        Imgproc.cvtColor(rgbaMat, bgrMat, Imgproc.COLOR_RGBA2BGR);
        Imgproc.cvtColor(bgrMat, grayMat, Imgproc.COLOR_BGR2GRAY);

        float t5 = Time.realtimeSinceStartup;
        cvMs = (t5 - t4) * 1000f;

        // ArUco detect + draw
        if (enableAruco && arucoDetector != null)
        {
            float td0 = Time.realtimeSinceStartup;

            // clear previous mats in lists
            foreach (var m in corners) m.Dispose();
            corners.Clear();
            foreach (var m in rejectedCorners) m.Dispose();
            rejectedCorners.Clear();
            ids.release();

            arucoDetector.detectMarkers(grayMat, corners, ids, rejectedCorners);

            detectedCount = (ids != null) ? (int)ids.total() : 0;

            // Build IDs string for HUD and draw
            if (detectedCount > 0)
            {
                int[] idVals = new int[detectedCount];
                ids.get(0, 0, idVals);

                Objdetect.drawDetectedMarkers(bgrMat, corners, ids, new Scalar(0, 255, 0));

                idsText = string.Join(",", idVals);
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

        // Pose estimation
        float tp0 = Time.realtimeSinceStartup;
        UpdatePoseIfEnabled(w, h);
        float tp1 = Time.realtimeSinceStartup;
        poseMs = (tp1 - tp0) * 1000f;

        // Output display texture
        if (showGrayscaleOnCpuQuad)
        {
            Imgproc.cvtColor(grayMat, outRgbaMat, Imgproc.COLOR_GRAY2RGBA);
        }
        else
        {
            Imgproc.cvtColor(bgrMat, outRgbaMat, Imgproc.COLOR_BGR2RGBA);
        }

        Utils.matToTexture2D(outRgbaMat, cpuTex);

        // CPU preview quad
        if (cpuPreviewRenderer != null)
            cpuPreviewRenderer.material.SetTexture(cpuPreviewTextureProperty, cpuTex);

        // Apply gizmo
        ApplyGizmo();

        // Input tuning
        if (enableTuningControls)
            UpdateTuningControls();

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

        // ArUco init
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

        // Pose mats
        cameraMatrix = new Mat(3, 3, CvType.CV_64FC1);
        distCoeffs = new MatOfDouble(0, 0, 0, 0, 0);

        rvecPose = new Mat(3, 1, CvType.CV_64FC1);
        tvecPose = new Mat(3, 1, CvType.CV_64FC1);
        rotMat = new Mat(3, 3, CvType.CV_64FC1);

        lastW = w;
        lastH = h;

        Debug.Log($"PCA->CPU allocated: {w}x{h} (downscale={downscale})");
    }

    private void UpdatePoseIfEnabled(int matW, int matH)
    {
        poseSeen = false;
        poseStable = false;
        poseId = -1;

        if (!enablePose) { stableCount = 0; return; }
        if (!enableAruco) { stableCount = 0; return; }
        if (detectedCount <= 0 || corners == null || ids == null) { stableCount = 0; return; }
        if (cameraMatrix == null || distCoeffs == null) { stableCount = 0; return; }

        // Select marker index
        int targetIndex = -1;
        int[] idVals = new int[detectedCount];
        ids.get(0, 0, idVals);

        if (poseTargetId >= 0)
        {
            for (int i = 0; i < idVals.Length; i++)
            {
                if (idVals[i] == poseTargetId) { targetIndex = i; break; }
            }
        }
        else
        {
            targetIndex = 0;
        }

        if (targetIndex < 0 || targetIndex >= corners.Count)
        {
            stableCount = 0;
            return;
        }

        // Extract 4 corner points (OpenCV order: TL, TR, BR, BL)
        Point[] imgPts = ExtractCornerPoints(corners[targetIndex]);
        if (imgPts == null || imgPts.Length != 4)
        {
            stableCount = 0;
            return;
        }

        float area = QuadArea(imgPts);
        if (area < minMarkerAreaPx)
        {
            stableCount = 0;
            return;
        }

        // Build camera matrix (currently Takashi baseline scaled to Mat size)
        BuildCameraMatrix_TakashiScaled(matW, matH);

        // Build object points
        MatOfPoint3f objPts = BuildMarkerObjectPoints(markerLengthMeters, markerOrigin);
        MatOfPoint2f imgPtsMat = new MatOfPoint2f(imgPts);

        bool ok = Calib3d.solvePnP(
            objPts,
            imgPtsMat,
            cameraMatrix,
            distCoeffs,
            rvecPose,
            tvecPose,
            false,
            Calib3d.SOLVEPNP_ITERATIVE
        );

        objPts.Dispose();
        imgPtsMat.Dispose();

        if (!ok)
        {
            stableCount = 0;
            return;
        }

        double tz = tvecPose.get(2, 0)[0];
        if (rejectNegativeZ && tz <= 0.0)
        {
            stableCount = 0;
            return;
        }

        Calib3d.Rodrigues(rvecPose, rotMat);

        // Convert OpenCV tvec -> Unity camera coords
        double tx = tvecPose.get(0, 0)[0];
        double ty = tvecPose.get(1, 0)[0];

        Vector3 posCamNow = new Vector3((float)tx, (float)(-ty), (float)tz);
        posCamNow += poseOffsetMeters;

        // Convert OpenCV rotation -> Unity camera rotation
        Quaternion rotCamNow = RotationFromCvToUnity(rotMat, posCamNow);

        poseSeen = true;
        poseId = idVals[targetIndex];
        posCam = posCamNow;
        rotCam = rotCamNow;

        // Stability counter
        stableCount = Mathf.Min(stableCount + 1, stableFramesRequired);
        poseStable = (stableCount >= stableFramesRequired);
    }

    private void ApplyGizmo()
    {
        if (tagAxisGizmo == null) return;

        bool show = poseSeen && (!hideGizmoWhenNotStable || poseStable);
        if (!show)
        {
            tagAxisGizmo.gameObject.SetActive(false);
            return;
        }

        tagAxisGizmo.gameObject.SetActive(true);

        Transform origin = (poseOriginOverride != null) ? poseOriginOverride : transform;

        // Position: origin.TransformPoint(posCam)
        Vector3 worldPos = origin.TransformPoint(posCam);
        tagAxisGizmo.position = worldPos;

        // Rotation: origin.rotation * rotCam
        tagAxisGizmo.rotation = origin.rotation * rotCam;
    }

    private void UpdateTuningControls()
    {
        if (!leftDev.isValid || !rightDev.isValid)
            CacheInputDevices();

        Vector2 leftStick = Vector2.zero;
        Vector2 rightStick = Vector2.zero;

        if (leftDev.isValid) leftDev.TryGetFeatureValue(UnityEngine.XR.CommonUsages.primary2DAxis, out leftStick);
        if (rightDev.isValid) rightDev.TryGetFeatureValue(UnityEngine.XR.CommonUsages.primary2DAxis, out rightStick);

        float dt = Time.unscaledDeltaTime;
        float step = tuneMetersPerSecond * dt;

        // Deadzone
        if (leftStick.magnitude < stickDeadzone) leftStick = Vector2.zero;
        if (rightStick.magnitude < stickDeadzone) rightStick = Vector2.zero;

        // Mapping:
        // Left stick X -> offset X
        // Left stick Y -> offset Y
        // Right stick Y -> offset Z
        if (leftStick != Vector2.zero)
        {
            poseOffsetMeters.x += leftStick.x * step;
            poseOffsetMeters.y += leftStick.y * step;
        }

        if (rightStick != Vector2.zero)
        {
            poseOffsetMeters.z += rightStick.y * step;
        }

        if (allowResetOffsetWithPrimaryButton && leftDev.isValid)
        {
            bool primaryButton;
            if (leftDev.TryGetFeatureValue(UnityEngine.XR.CommonUsages.primaryButton, out primaryButton) && primaryButton)
            {
                poseOffsetMeters = Vector3.zero;
            }
        }
    }

    private void BuildHudText(int srcW, int srcH, int matW, int matH)
    {
        sb.Length = 0;
        sb.AppendLine("PCA -> CPU -> OpenCV Bridge");
        sb.Append("Frames: ").Append(frameCount).AppendLine();
        sb.Append("Src: ").Append(srcW).Append(" x ").Append(srcH).AppendLine();
        sb.Append("CPU: ").Append(matW).Append(" x ").Append(matH)
          .Append("  (downscale=").Append(downscale).AppendLine();

        sb.Append("Readback: ").Append(readbackMs.ToString("F2")).Append(" ms").AppendLine();
        sb.Append("ToMat: ").Append(toMatMs.ToString("F2")).Append(" ms").AppendLine();
        sb.Append("CV: ").Append(cvMs.ToString("F2")).Append(" ms").AppendLine();

        sb.Append("Aruco: ").Append(detectedCount).Append("  (").Append(detectMs.ToString("F2")).Append(" ms)");
        if (detectedCount > 0) sb.Append("  IDs: ").Append(idsText);
        sb.AppendLine();

        sb.Append("Pose: ");
        sb.Append(enablePose ? "ON" : "OFF");
        sb.Append("  target=").Append(poseTargetId);
        sb.Append("  markerLen(m)=").Append(markerLengthMeters.ToString("F3"));
        sb.AppendLine();

        sb.Append("PoseTarget: ").Append(poseId >= 0 ? poseId.ToString() : "(none)");
        sb.Append("  seen=").Append(poseSeen ? "Y" : "N");
        sb.Append("  stable=").Append(stableCount).Append("/").Append(stableFramesRequired);
        sb.Append("  poseMs=").Append(poseMs.ToString("F2"));
        sb.AppendLine();

        sb.Append("posCam: (")
          .Append(posCam.x.ToString("F3")).Append(", ")
          .Append(posCam.y.ToString("F3")).Append(", ")
          .Append(posCam.z.ToString("F3")).Append(")");
        sb.Append("  PoseOffset: (")
          .Append(poseOffsetMeters.x.ToString("F3")).Append(", ")
          .Append(poseOffsetMeters.y.ToString("F3")).Append(", ")
          .Append(poseOffsetMeters.z.ToString("F3")).Append(")");
        sb.AppendLine();

        sb.Append("FPS: ").Append(fpsSmoothed.ToString("F1")).AppendLine();

        // Print camera matrix being used (Takashi scaled)
        AppendCameraMatrixInfo(sb, matW, matH);

        // Print PCA intrinsics (if assigned)
        AppendPcaInfoToHud(sb, matW, matH);

        debugHudText.text = sb.ToString();
    }

    private void AppendCameraMatrixInfo(StringBuilder sb, int matW, int matH)
    {
        float sx = (float)matW / takashi_baseW;
        float sy = (float)matH / takashi_baseH;

        float fx = takashi_fx * sx;
        float fy = takashi_fy * sy;
        float cx = takashi_cx * sx;
        float cy = takashi_cy * sy;

        sb.AppendLine();
        sb.AppendLine("CameraMatrix (Takashi scaled):");
        sb.Append("  base: ").Append(takashi_baseW).Append("x").Append(takashi_baseH)
          .Append("  mat: ").Append(matW).Append("x").Append(matH)
          .Append("  scale: ").Append(sx.ToString("F4")).Append(", ").Append(sy.ToString("F4"))
          .AppendLine();

        sb.Append("  fx,fy: ").Append(fx.ToString("F3")).Append(", ").Append(fy.ToString("F3"))
          .Append("  cx,cy: ").Append(cx.ToString("F3")).Append(", ").Append(cy.ToString("F3"))
          .AppendLine();
    }

    private void AppendPcaInfoToHud(StringBuilder sb, int matW, int matH)
    {
        if (!showPcaOnHud) return;

        sb.AppendLine();
        sb.AppendLine("PCA Intrinsics (Meta.XR.PassthroughCameraAccess):");

        if (pca == null)
        {
            sb.AppendLine("  PCA: (not assigned)");
            return;
        }

        sb.Append("  IsSupported: ").Append(PassthroughCameraAccess.IsSupported ? "Y" : "N");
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

        sb.Append("  fx,fy: ").Append(intr.FocalLength.x.ToString("F3"))
          .Append(", ").Append(intr.FocalLength.y.ToString("F3"))
          .Append("   cx,cy: ").Append(intr.PrincipalPoint.x.ToString("F3"))
          .Append(", ").Append(intr.PrincipalPoint.y.ToString("F3"))
          .AppendLine();

        sb.Append("  SensorRes: ").Append(intr.SensorResolution.x).Append("x").Append(intr.SensorResolution.y)
          .AppendLine();

        // Scale intrinsics from current camera resolution to the Mat size used for OpenCV.
        float sx = (cur.x > 0) ? (float)matW / cur.x : 1f;
        float sy = (cur.y > 0) ? (float)matH / cur.y : 1f;

        float fxS = intr.FocalLength.x * sx;
        float fyS = intr.FocalLength.y * sy;
        float cxS = intr.PrincipalPoint.x * sx;
        float cyS = intr.PrincipalPoint.y * sy;

        sb.Append("  Mat: ").Append(matW).Append("x").Append(matH)
          .Append("  Scale(Mat/Cur): ").Append(sx.ToString("F4")).Append(", ").Append(sy.ToString("F4"))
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

    private void BuildCameraMatrix_TakashiScaled(int matW, int matH)
    {
        // Scale from baseline 1280x720 (Takashi) to our current Mat size.
        double sx = (double)matW / takashi_baseW;
        double sy = (double)matH / takashi_baseH;

        double fx = takashi_fx * sx;
        double fy = takashi_fy * sy;
        double cx = takashi_cx * sx;
        double cy = takashi_cy * sy;

        cameraMatrix.put(0, 0, fx); cameraMatrix.put(0, 1, 0); cameraMatrix.put(0, 2, cx);
        cameraMatrix.put(1, 0, 0); cameraMatrix.put(1, 1, fy); cameraMatrix.put(1, 2, cy);
        cameraMatrix.put(2, 0, 0); cameraMatrix.put(2, 1, 0); cameraMatrix.put(2, 2, 1.0);
    }

    private static MatOfPoint3f BuildMarkerObjectPoints(float markerLenMeters, MarkerOrigin origin)
    {
        float L = markerLenMeters;
        float s = L * 0.5f;

        // OpenCV corners order from ArUco: TL, TR, BR, BL (clockwise)
        if (origin == MarkerOrigin.Center)
        {
            // X right, Y up, Z out of plane
            Point3 tl = new Point3(-s, +s, 0);
            Point3 tr = new Point3(+s, +s, 0);
            Point3 br = new Point3(+s, -s, 0);
            Point3 bl = new Point3(-s, -s, 0);
            return new MatOfPoint3f(tl, tr, br, bl);
        }
        else
        {
            // Bottom-left is (0,0,0), X right, Y up
            Point3 tl = new Point3(0, L, 0);
            Point3 tr = new Point3(L, L, 0);
            Point3 br = new Point3(L, 0, 0);
            Point3 bl = new Point3(0, 0, 0);
            return new MatOfPoint3f(tl, tr, br, bl);
        }
    }

    private static Point[] ExtractCornerPoints(Mat cornerMat)
    {
        if (cornerMat == null || cornerMat.empty()) return null;

        // cornerMat is typically 1x4 CV_32FC2
        float[] data = new float[8];
        cornerMat.get(0, 0, data);

        // data = [x0,y0, x1,y1, x2,y2, x3,y3] in TL,TR,BR,BL
        Point[] pts = new Point[4];
        pts[0] = new Point(data[0], data[1]);
        pts[1] = new Point(data[2], data[3]);
        pts[2] = new Point(data[4], data[5]);
        pts[3] = new Point(data[6], data[7]);
        return pts;
    }

    private static float QuadArea(Point[] p)
    {
        // Shoelace formula for polygon area (absolute value / 2)
        // p expected length 4
        if (p == null || p.Length != 4) return 0f;

        double sum =
            p[0].x * p[1].y - p[1].x * p[0].y +
            p[1].x * p[2].y - p[2].x * p[1].y +
            p[2].x * p[3].y - p[3].x * p[2].y +
            p[3].x * p[0].y - p[0].x * p[3].y;

        return (float)(System.Math.Abs(sum) * 0.5);
    }

    private Quaternion RotationFromCvToUnity(Mat Rcv, Vector3 posCamUnity)
    {
        // OpenCV camera coords: +X right, +Y down, +Z forward
        // Unity  camera coords: +X right, +Y up,   +Z forward
        // So: (x, y, z)_unity = ( x, -y, z )_opencv
        //
        // Columns of R are marker local axes expressed in camera coords.

        Vector3 right = new Vector3(
            (float)Rcv.get(0, 0)[0],
            -(float)Rcv.get(1, 0)[0],
            (float)Rcv.get(2, 0)[0]);

        Vector3 up = new Vector3(
            (float)Rcv.get(0, 1)[0],
            -(float)Rcv.get(1, 1)[0],
            (float)Rcv.get(2, 1)[0]);

        Vector3 forward = new Vector3(
            (float)Rcv.get(0, 2)[0],
            -(float)Rcv.get(1, 2)[0],
            (float)Rcv.get(2, 2)[0]);

        // Orthonormalize
        forward = forward.normalized;
        up = Vector3.ProjectOnPlane(up, forward).normalized;
        right = Vector3.Cross(up, forward).normalized;
        up = Vector3.Cross(forward, right).normalized;

        // Enforce: marker +Z (blue) points away from camera.
        // posCamUnity points from camera to marker (away from camera).
        if (enforceBlueAwayFromCamera && posCamUnity.sqrMagnitude > 1e-6f)
        {
            float dot = Vector3.Dot(forward, posCamUnity.normalized); // want dot > 0

            // Hysteresis: avoid chatter around 0
            if (!normalFlipState && dot < -normalDotHysteresis) normalFlipState = true;
            else if (normalFlipState && dot > normalDotHysteresis) normalFlipState = false;

            if (normalFlipState)
            {
                // 180° about X: keep right, flip up+forward
                forward = -forward;
                up = -up;
            }
        }

        return Quaternion.LookRotation(forward, up);
    }
}
