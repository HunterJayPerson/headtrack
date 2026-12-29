// Head tracking for Sky Rogue, which has none: a BepInEx 5 plugin. `sky_rogue.py` beside this builds and installs it.
//
// Sky Rogue flies with the mouse, so moving the mouse with your head steers the plane. This turns the camera instead,
// after the game has placed it, and leaves the mouse, keyboard and gamepad alone. The angles come from the shared
// memory that this tracker, opentrack and FreeTrack all write.
//
// Written for the C# 5 compiler that comes with Windows, and the game's .NET 3.5.
using System;
using System.Runtime.InteropServices;
using BepInEx;
using HarmonyLib;
using UnityEngine;

[BepInPlugin("headtrack.skyrogue", "Head tracking", "1.0.0")]
public class HeadTracking : BaseUnityPlugin
{
    [DllImport("kernel32", CharSet = CharSet.Unicode)] static extern IntPtr OpenFileMapping(uint access, bool inherit, string name);
    [DllImport("kernel32")] static extern IntPtr MapViewOfFile(IntPtr map, uint access, uint high, uint low, UIntPtr bytes);
    [DllImport("kernel32")] static extern bool UnmapViewOfFile(IntPtr at);
    [DllImport("kernel32")] static extern bool CloseHandle(IntPtr h);
    const uint READ = 4;

    static IntPtr at;                          // the tracker's memory: a counter, then the angles from byte 12
    static int count;
    static float heard = -99, looked = -99, ease;
    static Quaternion head = Quaternion.identity;

    static Quaternion given, shown;            // the camera as the game left it, and as we left it
    static Vector3 givenAt, shownAt;
    static Transform mine;

    void Awake()
    {
        Harmony.CreateAndPatchAll(typeof(HeadTracking));
        Logger.LogInfo("ready");
    }

    // Once a frame. Eases in when a tracker starts and back to straight ahead when it stops.
    void Update()
    {
        float now = Time.realtimeSinceStartup;
        if (now - heard > 0.5f && now - looked > 2)       // nothing new: the tracker may have been restarted
        {
            looked = now;
            if (at != IntPtr.Zero) UnmapViewOfFile(at);
            at = IntPtr.Zero;
            IntPtr map = OpenFileMapping(READ, false, "FT_SharedMem");
            if (map != IntPtr.Zero)
            {
                at = MapViewOfFile(map, READ, 0, 0, UIntPtr.Zero);
                CloseHandle(map);
                if (at != IntPtr.Zero) count = Marshal.ReadInt32(at);
            }
        }
        if (at != IntPtr.Zero && Marshal.ReadInt32(at) != count)
        {
            count = Marshal.ReadInt32(at);
            heard = now;
            // They send left, down and left tilt as positive, in radians. Unity turns right, down and left.
            head = Quaternion.Euler(Angle(16), -Angle(12), Angle(20));
        }
        ease = Mathf.MoveTowards(ease, now - heard < 0.5f ? 1 : 0, Time.unscaledDeltaTime * 3);
    }

    static float Angle(int offset)
    {
        float v = BitConverter.ToSingle(BitConverter.GetBytes(Marshal.ReadInt32(at, offset)), 0) * Mathf.Rad2Deg;
        return float.IsNaN(v) || float.IsInfinity(v) ? 0 : v;
    }

    // The game eases its camera on from wherever it was, so take our turn off first, or the two would add up.
    [HarmonyPatch(typeof(FlightCamera), "Update"), HarmonyPrefix]
    static void Before(FlightCamera __instance)
    {
        Transform t = __instance.transform;
        if (t == mine && t.localRotation == shown && t.localPosition == shownAt)
        {
            t.localRotation = given;
            t.localPosition = givenAt;
        }
    }

    // In the cockpit, look around. Behind the plane, swing around it, as the game's own look button does.
    [HarmonyPatch(typeof(FlightCamera), "Update"), HarmonyPostfix]
    static void After(FlightCamera __instance, Transform ___lookTarget)
    {
        if (ease == 0 || ___lookTarget == null || (mine != null && mine != __instance.transform)) return;
        if (__instance.mode == EFlightCameraMode.FlyBy) return;      // it stands outside and watches the plane go by
        Transform t = mine = __instance.transform;
        given = t.localRotation;
        givenAt = t.localPosition;
        Vector3 centre = ___lookTarget.position, away = t.InverseTransformDirection(t.position - centre);
        t.rotation = t.rotation * Quaternion.Slerp(Quaternion.identity, head, ease);
        t.position = centre + t.TransformDirection(away);
        shown = t.localRotation;
        shownAt = t.localPosition;
    }
}
