using UnityEngine;
using System.Text;

// Enox OpenCV for Unity
using OpenCVForUnity.CoreModule;
using OpenCVForUnity.Calib3dModule;

public class ArucoPoseGizmo : MonoBehaviour
{
    [Header("Inputs")]
    [Tooltip("Drag the GameObject that has ArucoDetectorBridge, or drag the component itself.")]
    [SerializeField] private ArucoDetectorBridge detector;

    [Header("Pose Settings")]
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

    [Tooltip("Minimum marker area in pixels (in detector Mat space) to accept pose.")]
    [SerializeField] private float minMarkerAreaPx = 500f;

    [Tooltip("Require N consecutive 'seen' frames before marking pose stable.")]
    [SerializeField] private int stableFramesRequired = 6;

    [Header("Gizmo Placement")]
    [SerializeField] private Transform tagGizmo; // TagAxisGizmo root or TagGizmoCube
    [SerializeField] private bool hideGizmoWhenNotStable = true;

    [Tooltip("Optional override for pose origin (e.g., LeftPcaOrigin). If null, uses this GameObject's transform.")]
    [SerializeField] private Transform poseOriginOverride;

    [Tooltip("Manual offset applied in Unity camera coordinates (x right, y up, z forward).")]
    [SerializeField] private Vector3 poseOffsetMeters = Vector3.zero;

    [Header("Orientation Policy")]
    [Tooltip("If true, force the marker +Z (blue) axis to point away from the camera.")]
    [SerializeField] private bool enforceBlueAwayFromCamera = true;

    [Range(0.0f, 0.5f)]
    [SerializeField] private float normalDotHysteresis = 0.10f;

    [Header("SolvePnP Camera Intrinsics (temporary baseline)")]
    [Tooltip("Takashi-style baseline intrinsics measured at 1280x720. Scaled to detector Mat size.")]
    [SerializeField] private float takashi_fx = 711.111f;
    [SerializeField] private float takashi_fy = 711.111f;
    [SerializeField] private float takashi_cx = 640.0f;
    [SerializeField] private float takashi_cy = 360.0f;
    [SerializeField] private int takashi_baseW = 1280;
    [SerializeField] private int takashi_baseH = 720;

    [Header("HUD (optional)")]
    [SerializeField] private TextMesh poseHudText;
    [SerializeField] private float hudUpdateHz = 5f;

    // ----------------------------
    // Internal
    // ----------------------------
    private Mat cameraMatrix;
    private MatOfDouble distCoeffs;
    private Mat rvecPose;
    private Mat tvecPose;
    private Mat rotMat;

    private bool poseSeen = false;
    private bool poseStable = false;
    private int stableCount = 0;
    private int poseId = -1;

    private Vector3 posCam = Vector3.zero;       // Unity camera coords (x right, y up, z forward)
    private Quaternion rotCam = Quaternion.identity;

    private bool normalFlipState = false;

    private float hudTimer = 0f;
    private readonly StringBuilder sb = new StringBuilder(512);

    void OnDisable()
    {
        if (cameraMatrix != null) { cameraMatrix.Dispose(); cameraMatrix = null; }
        if (distCoeffs != null) { distCoeffs.Dispose(); distCoeffs = null; }
        if (rvecPose != null) { rvecPose.Dispose(); rvecPose = null; }
        if (tvecPose != null) { tvecPose.Dispose(); tvecPose = null; }
        if (rotMat != null) { rotMat.Dispose(); rotMat = null; }
    }

    void Start()
    {
        cameraMatrix = new Mat(3, 3, CvType.CV_64FC1);
        distCoeffs = new MatOfDouble(0, 0, 0, 0, 0); // assume no distortion for now
        rvecPose = new Mat(3, 1, CvType.CV_64FC1);
        tvecPose = new Mat(3, 1, CvType.CV_64FC1);
        rotMat = new Mat(3, 3, CvType.CV_64FC1);
    }

    void Update()
    {
        UpdatePose();

        ApplyGizmo();

        UpdateHud();
    }

    private void UpdatePose()
    {
        poseSeen = false;
        poseStable = false;
        poseId = -1;

        if (!enablePose) { stableCount = 0; return; }
        if (detector == null) { stableCount = 0; return; }
        if (!detector.HasDetections) { stableCount = 0; return; }

        int detectedCount = detector.DetectedCount;
        var ids = detector.IdsMat;
        var corners = detector.Corners;

        if (ids == null || corners == null || detectedCount <= 0) { stableCount = 0; return; }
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

        // Build camera matrix scaled to detector Mat size
        BuildCameraMatrix_TakashiScaled(detector.MatWidth, detector.MatHeight);

        // Build object points + run solvePnP
        using (MatOfPoint3f objPts = BuildMarkerObjectPoints(markerLengthMeters, markerOrigin))
        using (MatOfPoint2f imgPtsMat = new MatOfPoint2f(imgPts))
        {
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

            if (!ok)
            {
                stableCount = 0;
                return;
            }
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
        if (tagGizmo == null) return;

        bool show = poseSeen && (!hideGizmoWhenNotStable || poseStable);
        if (!show)
        {
            tagGizmo.gameObject.SetActive(false);
            return;
        }

        tagGizmo.gameObject.SetActive(true);

        Transform origin = (poseOriginOverride != null) ? poseOriginOverride : transform;

        // Position: origin.TransformPoint(posCam)
        tagGizmo.position = origin.TransformPoint(posCam);

        // Rotation: origin.rotation * rotCam
        tagGizmo.rotation = origin.rotation * rotCam;
    }

    private void UpdateHud()
    {
        if (poseHudText == null || hudUpdateHz <= 0f) return;

        hudTimer += Time.unscaledDeltaTime;
        float period = 1f / hudUpdateHz;
        if (hudTimer < period) return;
        hudTimer = 0f;

        sb.Length = 0;
        sb.AppendLine("ArucoPoseGizmo");
        sb.Append("Pose: ").Append(enablePose ? "ON" : "OFF")
          .Append("  target=").Append(poseTargetId)
          .Append("  markerLen(m)=").Append(markerLengthMeters.ToString("F3"))
          .Append("  origin=").Append(markerOrigin)
          .AppendLine();

        sb.Append("PoseTarget: ").Append(poseId >= 0 ? poseId.ToString() : "(none)")
          .Append("  seen=").Append(poseSeen ? "Y" : "N")
          .Append("  stable=").Append(stableCount).Append("/").Append(stableFramesRequired)
          .AppendLine();

        sb.Append("posCam: (")
          .Append(posCam.x.ToString("F3")).Append(", ")
          .Append(posCam.y.ToString("F3")).Append(", ")
          .Append(posCam.z.ToString("F3")).Append(")")
          .Append("  PoseOffset: (")
          .Append(poseOffsetMeters.x.ToString("F3")).Append(", ")
          .Append(poseOffsetMeters.y.ToString("F3")).Append(", ")
          .Append(poseOffsetMeters.z.ToString("F3")).Append(")")
          .AppendLine();

        AppendCameraMatrixInfo(sb, detector != null ? detector.MatWidth : 0, detector != null ? detector.MatHeight : 0);

        poseHudText.text = sb.ToString();
    }

    private void AppendCameraMatrixInfo(StringBuilder sb, int matW, int matH)
    {
        if (matW <= 0 || matH <= 0) return;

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

    private void BuildCameraMatrix_TakashiScaled(int matW, int matH)
    {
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

        // OpenCV corners order from ArUco: TL, TR, BR, BL
        if (origin == MarkerOrigin.Center)
        {
            Point3 tl = new Point3(-s, +s, 0);
            Point3 tr = new Point3(+s, +s, 0);
            Point3 br = new Point3(+s, -s, 0);
            Point3 bl = new Point3(-s, -s, 0);
            return new MatOfPoint3f(tl, tr, br, bl);
        }
        else
        {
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
        if (enforceBlueAwayFromCamera && posCamUnity.sqrMagnitude > 1e-6f)
        {
            float dot = Vector3.Dot(forward, posCamUnity.normalized); // want dot > 0

            // Hysteresis to avoid chatter
            if (!normalFlipState && dot < -normalDotHysteresis) normalFlipState = true;
            else if (normalFlipState && dot > normalDotHysteresis) normalFlipState = false;

            if (normalFlipState)
            {
                forward = -forward;
                up = -up;
            }
        }

        return Quaternion.LookRotation(forward, up);
    }
}

