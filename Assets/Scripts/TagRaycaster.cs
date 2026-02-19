using UnityEngine;

public class TagRaycaster : MonoBehaviour
{
    [Header("Inputs")]
    [SerializeField] private ArucoDetectorBridge detector;
    [SerializeField] private Camera rayCamera;

    [Header("Target")]
    [SerializeField] private int targetId = 6;

    [Header("Raycast")]
    [SerializeField] private float maxDistance = 6f;
    [SerializeField] private LayerMask environmentMask = ~0;
    [SerializeField] private bool flipYFromOpenCV = true;

    [Header("Placement")]
    [SerializeField] private Transform placementRoot;
    [SerializeField] private bool orientToSurfaceNormal = true;

    [Tooltip("0 = no smoothing. Higher = smoother.")]
    [SerializeField] private float positionSmoothing = 0f;

    [Header("Locking")]
    [SerializeField] private bool lockAfterStable = false;
    [SerializeField] private int stableFramesRequired = 10;

    [Header("Debug")]
    [SerializeField] private bool drawDebugRay = true;
    [SerializeField] private Color debugRayColor = Color.cyan;
    [SerializeField] private TextMesh debugText;

    private int stableFrames = 0;
    private bool locked = false;

    // Use LateUpdate so detector.Update() has run this frame
    private void LateUpdate()
    {
        if (detector == null || rayCamera == null || placementRoot == null)
        {
            if (debugText != null)
                debugText.text = "TagRaycaster: missing refs (detector / rayCamera / placementRoot)";
            return;
        }

        if (locked)
        {
            if (debugText != null) debugText.text = "TagRaycaster: LOCKED";
            return;
        }

        // Ask detector for the marker center in DETECTION MAT pixels
        if (!detector.TryGetMarkerCenterPx(targetId, out Vector2 centerPx))
        {
            stableFrames = 0;
            if (debugText != null) debugText.text = $"TagRaycaster: no marker id={targetId}";
            return;
        }

        // Detection mat size
        int w = detector.MatWidth;
        int h = detector.MatHeight;
        if (w <= 0 || h <= 0)
        {
            stableFrames = 0;
            if (debugText != null) debugText.text = "TagRaycaster: mat size not ready";
            return;
        }

        // px -> viewport UV
        float u = Mathf.Clamp01(centerPx.x / w);
        float v = Mathf.Clamp01(centerPx.y / h);
        if (flipYFromOpenCV) v = 1f - v;

        Ray ray = rayCamera.ViewportPointToRay(new Vector3(u, v, 0f));

        if (drawDebugRay)
            Debug.DrawRay(ray.origin, ray.direction * maxDistance, debugRayColor);

        if (!Physics.Raycast(ray, out RaycastHit hit, maxDistance, environmentMask, QueryTriggerInteraction.Ignore))
        {
            stableFrames = 0;
            if (debugText != null) debugText.text = "TagRaycaster: ray missed (no collider hit)";
            return;
        }

        stableFrames++;

        // Position (optional smoothing)
        if (positionSmoothing <= 0f)
        {
            placementRoot.position = hit.point;
        }
        else
        {
            float t = 1f - Mathf.Exp(-positionSmoothing * Time.deltaTime);
            placementRoot.position = Vector3.Lerp(placementRoot.position, hit.point, t);
        }

        // Rotation
        if (orientToSurfaceNormal)
        {
            Vector3 fwd = -hit.normal;
            if (fwd.sqrMagnitude < 1e-6f) fwd = -ray.direction;
            placementRoot.rotation = Quaternion.LookRotation(fwd, Vector3.up);
        }
        else
        {
            placementRoot.rotation = Quaternion.LookRotation(-ray.direction, Vector3.up);
        }

        if (debugText != null)
        {
            debugText.text =
                "TagRaycaster\n" +
                $"id: {targetId}\n" +
                $"px: ({centerPx.x:F1},{centerPx.y:F1})  mat: {w}x{h}\n" +
                $"uv: ({u:F3},{v:F3})\n" +
                $"hit: {hit.collider.name}\n" +
                $"stable: {stableFrames}/{stableFramesRequired}";
        }

        if (lockAfterStable && stableFrames >= stableFramesRequired)
            locked = true;
    }
}
