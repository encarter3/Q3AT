using UnityEngine;

[DisallowMultipleComponent]
public class TagPoseWireframe : MonoBehaviour
{
    [Header("Size")]
    [Tooltip("Marker side length (meters). Should match the physical tag.")]
    [SerializeField] private float markerLengthMeters = 0.10f;

    [Tooltip("Height of the top rectangle as a multiple of marker length.")]
    [SerializeField] private float heightMultiplier = 1.0f;

    [Tooltip("If enabled, the GREEN rectangle is extruded toward the camera (local -Z).")]
    [SerializeField] private bool greenTowardCamera = true;

    [Header("Look")]
    [SerializeField] private float lineWidth = 0.004f;

    [Tooltip("Optional. If null, a runtime material is created (Sprites/Default).")]
    [SerializeField] private Material lineMaterial;

    [Header("Axes (optional)")]
    [SerializeField] private bool showAxes = true;

    [Tooltip("Axis length as a multiple of marker length.")]
    [SerializeField] private float axisLengthMultiplier = 0.75f;

    [Tooltip("Flip the DRAWN Y axis so it points UP in your view (does not change pose).")]
    [SerializeField] private bool drawYAxisUp = true;

    [Tooltip("Flip the DRAWN Z axis so it points AWAY from you (does not change pose).")]
    [SerializeField] private bool drawZAxisAway = true;

    // Line renderers
    private LineRenderer lrBottom;       // RED, z=0
    private LineRenderer lrTop;          // GREEN, z=±h
    private LineRenderer[] lrSides;      // BLUE, 4 edges
    private LineRenderer lrAxisX;        // RED
    private LineRenderer lrAxisY;        // GREEN
    private LineRenderer lrAxisZ;        // BLUE

    private float lastL = -1f;
    private float lastHM = -1f;
    private float lastW = -1f;
    private bool lastShowAxes;
    private bool lastGreenTowardCamera;
    private bool lastDrawYUp;
    private bool lastDrawZAway;

    void Awake()
    {
        EnsureBuilt();
        RebuildIfNeeded(force: true);
    }

    void OnEnable()
    {
        EnsureBuilt();
        RebuildIfNeeded(force: true);
    }

    private void Update()
    {
        RebuildIfNeeded(force: false);
    }

    private void RebuildIfNeeded(bool force)
    {
        if (!force &&
            Mathf.Approximately(markerLengthMeters, lastL) &&
            Mathf.Approximately(heightMultiplier, lastHM) &&
            Mathf.Approximately(lineWidth, lastW) &&
            showAxes == lastShowAxes &&
            greenTowardCamera == lastGreenTowardCamera &&
            drawYAxisUp == lastDrawYUp &&
            drawZAxisAway == lastDrawZAway)
        {
            return;
        }

        EnsureBuilt();
        RebuildGeometry();

        lastL = markerLengthMeters;
        lastHM = heightMultiplier;
        lastW = lineWidth;
        lastShowAxes = showAxes;
        lastGreenTowardCamera = greenTowardCamera;
        lastDrawYUp = drawYAxisUp;
        lastDrawZAway = drawZAxisAway;
    }

    private void EnsureBuilt()
    {
        if (lrSides == null || lrSides.Length != 4)
            lrSides = new LineRenderer[4];

        if (lineMaterial == null)
        {
            Shader sh = Shader.Find("Sprites/Default");
            if (sh == null) sh = Shader.Find("Universal Render Pipeline/Unlit");
            lineMaterial = new Material(sh);
        }

        lrBottom = lrBottom ? lrBottom : GetOrCreateLR("LR_Bottom_Red", transform);
        lrTop = lrTop ? lrTop : GetOrCreateLR("LR_Top_Green", transform);

        for (int i = 0; i < 4; i++)
            lrSides[i] = lrSides[i] ? lrSides[i] : GetOrCreateLR($"LR_Side_Blue_{i}", transform);

        lrAxisX = lrAxisX ? lrAxisX : GetOrCreateLR("LR_AxisX_Red", transform);
        lrAxisY = lrAxisY ? lrAxisY : GetOrCreateLR("LR_AxisY_Green", transform);
        lrAxisZ = lrAxisZ ? lrAxisZ : GetOrCreateLR("LR_AxisZ_Blue", transform);

        ConfigureCommon(lrBottom);
        ConfigureCommon(lrTop);
        for (int i = 0; i < 4; i++) ConfigureCommon(lrSides[i]);
        ConfigureCommon(lrAxisX);
        ConfigureCommon(lrAxisY);
        ConfigureCommon(lrAxisZ);

        ConfigureLoopRect(lrBottom, Color.red);
        ConfigureLoopRect(lrTop, Color.green);
        for (int i = 0; i < 4; i++) ConfigureSegment(lrSides[i], Color.blue);

        ConfigureSegment(lrAxisX, Color.red);
        ConfigureSegment(lrAxisY, Color.green);
        ConfigureSegment(lrAxisZ, Color.blue);
    }

    private LineRenderer GetOrCreateLR(string childName, Transform parent)
    {
        Transform t = parent.Find(childName);
        if (t == null)
        {
            var go = new GameObject(childName);
            go.transform.SetParent(parent, false);
            t = go.transform;
        }

        var lr = t.GetComponent<LineRenderer>();
        if (lr == null) lr = t.gameObject.AddComponent<LineRenderer>();
        return lr;
    }

    private void ConfigureCommon(LineRenderer lr)
    {
        lr.useWorldSpace = false;
        lr.material = lineMaterial;
        lr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        lr.receiveShadows = false;
        lr.motionVectorGenerationMode = UnityEngine.MotionVectorGenerationMode.ForceNoMotion;

        lr.numCapVertices = 0;
        lr.numCornerVertices = 0;
        lr.textureMode = LineTextureMode.Stretch;

        lr.startWidth = lineWidth;
        lr.endWidth = lineWidth;
    }

    private void ConfigureLoopRect(LineRenderer lr, Color c)
    {
        lr.loop = true;
        lr.positionCount = 4;
        lr.startColor = c;
        lr.endColor = c;
    }

    private void ConfigureSegment(LineRenderer lr, Color c)
    {
        lr.loop = false;
        lr.positionCount = 2;
        lr.startColor = c;
        lr.endColor = c;
    }

    private void RebuildGeometry()
    {
        float L = Mathf.Max(0.001f, markerLengthMeters);
        float s = L * 0.5f;
        float h = Mathf.Max(0.001f, L * Mathf.Max(0.05f, heightMultiplier));

        // RED stays on marker plane z=0
        float zBottom = 0f;

        // GREEN extrudes toward camera if enabled => negative local Z
        float zTop = greenTowardCamera ? -h : +h;

        Vector3 A = new Vector3(-s, -s, zBottom);
        Vector3 B = new Vector3(+s, -s, zBottom);
        Vector3 C = new Vector3(+s, +s, zBottom);
        Vector3 D = new Vector3(-s, +s, zBottom);

        Vector3 A2 = new Vector3(-s, -s, zTop);
        Vector3 B2 = new Vector3(+s, -s, zTop);
        Vector3 C2 = new Vector3(+s, +s, zTop);
        Vector3 D2 = new Vector3(-s, +s, zTop);

        // Rectangles
        lrBottom.SetPosition(0, A);
        lrBottom.SetPosition(1, B);
        lrBottom.SetPosition(2, C);
        lrBottom.SetPosition(3, D);

        lrTop.SetPosition(0, A2);
        lrTop.SetPosition(1, B2);
        lrTop.SetPosition(2, C2);
        lrTop.SetPosition(3, D2);

        // Sides
        lrSides[0].SetPosition(0, A); lrSides[0].SetPosition(1, A2);
        lrSides[1].SetPosition(0, B); lrSides[1].SetPosition(1, B2);
        lrSides[2].SetPosition(0, C); lrSides[2].SetPosition(1, C2);
        lrSides[3].SetPosition(0, D); lrSides[3].SetPosition(1, D2);

        // Axes (visual-only flips)
        float axisLen = Mathf.Max(0.001f, L * Mathf.Max(0.05f, axisLengthMultiplier));

        lrAxisX.gameObject.SetActive(showAxes);
        lrAxisY.gameObject.SetActive(showAxes);
        lrAxisZ.gameObject.SetActive(showAxes);

        if (showAxes)
        {
            float ySign = drawYAxisUp ? -1f : 1f;
            float zSign = drawZAxisAway ? -1f : 1f;

            lrAxisX.SetPosition(0, Vector3.zero);
            lrAxisX.SetPosition(1, new Vector3(axisLen, 0, 0));

            lrAxisY.SetPosition(0, Vector3.zero);
            lrAxisY.SetPosition(1, new Vector3(0, ySign * axisLen, 0));

            lrAxisZ.SetPosition(0, Vector3.zero);
            lrAxisZ.SetPosition(1, new Vector3(0, 0, zSign * axisLen));
        }
    }
}
