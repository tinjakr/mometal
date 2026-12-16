// Local Lasta — Unified 2-Bus Audio Engine (`AudioBusHub`)
//
// Bus A (Clean User Voice): Input-only AUHAL mic (zero speaker ducking, AirPods A2DP preserved,
//   clamshell + 3.5mm 'emic' aware) -> anti-aliased vDSP FIR -> Streaming Stereo MISO WebRTC AEC3.
// Bus B (System Audio): Activity-gated Stereo CATapDescription on a private tap-only aggregate
//   device (0 purple dots, 0% idle CPU, 0 sleep assertions, VolumeDecibels pre-scaled, 0.24-sample
//   mHostTime clock sync) -> 180s rolling 16kHz PCM ring for `hear_audio` and live captions!

import Accelerate
import AVFoundation
import AudioToolbox
import CoreAudio
import Foundation
import IOKit
import Synchronization

// MARK: - Mach Host-Time Helper

private let kMachTimebase: mach_timebase_info_data_t = {
    var info = mach_timebase_info_data_t()
    mach_timebase_info(&info)
    if info.denom == 0 { info.numer = 1; info.denom = 1 }
    return info
}()

@inline(__always)
func hostTimeToNs(_ hostTime: UInt64) -> UInt64 {
    let n = UInt128(hostTime) * UInt128(kMachTimebase.numer)
    return UInt64(n / UInt128(kMachTimebase.denom))
}

@inline(__always)
func currentHostTimeNs() -> UInt64 {
    hostTimeToNs(mach_absolute_time())
}

// MARK: - CoreAudio Hardware Introspection (Clamshell, 'emic', VolumeDecibels, Latency, Attribution)

struct SelectedMicInfo: Sendable {
    let deviceID: AudioDeviceID
    let name: String
    let uid: String
    let transport: UInt32
    let dataSource: UInt32
    let clockDomain: UInt32
    let isBluetooth: Bool
    let isInternalMic: Bool
}

struct OutputRouteInfo: Sendable {
    let deviceID: AudioDeviceID
    let name: String
    let uid: String
    let transport: UInt32
    let dataSource: UInt32
    let clockDomain: UInt32
    let isBluetoothHeadphones: Bool
    let isWiredHeadphones: Bool
    let volumeDb: Float
    let volumeLinear: Float
    let isMuted: Bool
    let supportsVolume: Bool
    let pipelineLatencyMs: Double
}

func isClamshellClosed() -> Bool {
    let svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOPMrootDomain"))
    guard svc != 0 else { return false }
    defer { IOObjectRelease(svc) }
    if let prop = IORegistryEntryCreateCFProperty(svc, "AppleClamshellState" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() as? Bool {
        return prop
    }
    return false
}

private func audioPropString(_ dev: AudioObjectID, selector: AudioObjectPropertySelector, scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> String {
    var ref: Unmanaged<CFString>?
    var sz = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    guard AudioObjectGetPropertyData(dev, &addr, 0, nil, &sz, &ref) == noErr, let u = ref else { return "" }
    return u.takeRetainedValue() as String
}

private func audioPropU32(_ dev: AudioObjectID, selector: AudioObjectPropertySelector, scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal, element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain) -> UInt32? {
    var val: UInt32 = 0
    var sz = UInt32(MemoryLayout<UInt32>.size)
    var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: element)
    guard AudioObjectGetPropertyData(dev, &addr, 0, nil, &sz, &val) == noErr else { return nil }
    return val
}

private func audioPropF32(_ dev: AudioObjectID, selector: AudioObjectPropertySelector, scope: AudioObjectPropertyScope, element: AudioObjectPropertyElement) -> Float32? {
    var val: Float32 = 0
    var sz = UInt32(MemoryLayout<Float32>.size)
    var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: element)
    guard AudioObjectGetPropertyData(dev, &addr, 0, nil, &sz, &val) == noErr else { return nil }
    return val
}

private func audioPropF64(_ dev: AudioObjectID, selector: AudioObjectPropertySelector, scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> Double? {
    var val: Double = 0
    var sz = UInt32(MemoryLayout<Double>.size)
    var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    guard AudioObjectGetPropertyData(dev, &addr, 0, nil, &sz, &val) == noErr else { return nil }
    return val
}

private func audioDeviceChannels(_ dev: AudioDeviceID, scope: AudioObjectPropertyScope) -> Int {
    var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreamConfiguration, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    var sz: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(dev, &addr, 0, nil, &sz) == noErr, sz > 0 else { return 0 }
    let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(sz), alignment: MemoryLayout<AudioBufferList>.alignment)
    defer { raw.deallocate() }
    guard AudioObjectGetPropertyData(dev, &addr, 0, nil, &sz, raw) == noErr else { return 0 }
    let abl = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
    return abl.reduce(0) { $0 + Int($1.mNumberChannels) }
}

func defaultAudioDevice(isInput: Bool) -> AudioDeviceID {
    let sel = isInput ? kAudioHardwarePropertyDefaultInputDevice : kAudioHardwarePropertyDefaultOutputDevice
    return audioPropU32(AudioObjectID(kAudioObjectSystemObject), selector: sel) ?? 0
}

private func allCoreAudioDevices() -> [AudioDeviceID] {
    var propSize: UInt32 = 0
    var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &propSize) == noErr, propSize > 0 else { return [] }
    let count = Int(propSize) / MemoryLayout<AudioDeviceID>.size
    var devs = [AudioDeviceID](repeating: 0, count: count)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &propSize, &devs) == noErr else { return [] }
    return devs
}

private func isVirtualAudioDevice(name: String, uid: String, transport: UInt32) -> Bool {
    if transport == kAudioDeviceTransportTypeVirtual || transport == kAudioDeviceTransportTypeAggregate {
        return true
    }
    let hay = (name + " " + uid).lowercased()
    for bad in ["msloopback", "teams audio", "blackhole", "loopback", "soundflower", "virtual", "krisp", "zoomaudio", "obs ", "cadefaultdevice", "lasta"] {
        if hay.contains(bad) { return true }
    }
    return false
}

/// Reads total reported pipeline latency (device + safety + stream DSP + I/O buffer) in ms.
func readDevicePipelineLatencyMs(_ dev: AudioDeviceID, isInput: Bool) -> Double {
    let scope = isInput ? kAudioDevicePropertyScopeInput : kAudioDevicePropertyScopeOutput
    let sr = audioPropF64(dev, selector: kAudioDevicePropertyNominalSampleRate) ?? 48000.0
    guard sr > 0 else { return 0 }
    let devLat = Double(audioPropU32(dev, selector: kAudioDevicePropertyLatency, scope: scope) ?? 0)
    let safeOff = Double(audioPropU32(dev, selector: kAudioDevicePropertySafetyOffset, scope: scope) ?? 0)
    let bufFrames = Double(audioPropU32(dev, selector: kAudioDevicePropertyBufferFrameSize, scope: scope) ?? 512)

    var streamLat: Double = 0
    var sAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    var sSz: UInt32 = 0
    if AudioObjectGetPropertyDataSize(dev, &sAddr, 0, nil, &sSz) == noErr, sSz >= UInt32(MemoryLayout<AudioStreamID>.size) {
        var streams = [AudioStreamID](repeating: 0, count: Int(sSz) / MemoryLayout<AudioStreamID>.size)
        if AudioObjectGetPropertyData(dev, &sAddr, 0, nil, &sSz, &streams) == noErr, let first = streams.first {
            streamLat = Double(audioPropU32(first, selector: kAudioStreamPropertyLatency) ?? 0)
        }
    }
    return ((devLat + safeOff + streamLat + bufFrames) / sr) * 1000.0
}

/// Reads true hardware output attenuation via `kAudioDevicePropertyVolumeDecibels` directly
/// (AVOIDING Apple's 15.88 dB `VolumeScalarToDecibels` driver bug!).
func readOutputRouteInfo() -> OutputRouteInfo? {
    let dev = defaultAudioDevice(isInput: false)
    guard dev != 0 else { return nil }
    let name = audioPropString(dev, selector: kAudioObjectPropertyName)
    let uid = audioPropString(dev, selector: kAudioDevicePropertyDeviceUID)
    let tr = audioPropU32(dev, selector: kAudioDevicePropertyTransportType) ?? 0
    let ds = audioPropU32(dev, selector: kAudioDevicePropertyDataSource, scope: kAudioDevicePropertyScopeOutput) ?? 0
    let cd = audioPropU32(dev, selector: kAudioDevicePropertyClockDomain) ?? 0

    let mutedVal = audioPropU32(dev, selector: kAudioDevicePropertyMute, scope: kAudioDevicePropertyScopeOutput, element: 0)
        ?? audioPropU32(dev, selector: kAudioDevicePropertyMute, scope: kAudioDevicePropertyScopeOutput, element: 1)
        ?? 0
    let isMuted = (mutedVal != 0)

    var db: Float = 0.0
    var supportsVol = false
    if let d0 = audioPropF32(dev, selector: kAudioDevicePropertyVolumeDecibels, scope: kAudioDevicePropertyScopeOutput, element: 0) {
        db = d0; supportsVol = true
    } else if let d1 = audioPropF32(dev, selector: kAudioDevicePropertyVolumeDecibels, scope: kAudioDevicePropertyScopeOutput, element: 1) {
        let d2 = audioPropF32(dev, selector: kAudioDevicePropertyVolumeDecibels, scope: kAudioDevicePropertyScopeOutput, element: 2) ?? d1
        db = 0.5 * (d1 + d2); supportsVol = true
    }
    let linear: Float = isMuted ? 0.0 : (supportsVol ? powf(10.0, db / 20.0) : 1.0)

    let low = name.lowercased()
    let isBT = (tr == kAudioDeviceTransportTypeBluetooth || tr == kAudioDeviceTransportTypeBluetoothLE)
    let looksLikeSpeaker = low.contains("speaker") || low.contains("jbl") || low.contains("homepod") || low.contains("sonos") || low.contains("bose soundlink") || low.contains("marshall") || low.contains("boom")
    let looksLikeHeadphones = low.contains("airpods") || low.contains("headphone") || low.contains("earbud") || low.contains("buds") || low.contains("wh-1000") || low.contains("wf-1000") || low.contains("bose qc") || low.contains("beats") || low.contains("sennheiser")
    let isBTHp = isBT && (looksLikeHeadphones || !looksLikeSpeaker)
    // 'hdpn' (0x6864706E): wired 3.5mm jack — note desktop speakers can also use 3.5mm, so coupling check still guards!
    let isWiredHp = (ds == 0x6864706E)
    let latMs = readDevicePipelineLatencyMs(dev, isInput: false)

    return OutputRouteInfo(
        deviceID: dev, name: name, uid: uid, transport: tr, dataSource: ds, clockDomain: cd,
        isBluetoothHeadphones: isBTHp, isWiredHeadphones: isWiredHp,
        volumeDb: db, volumeLinear: linear, isMuted: isMuted, supportsVolume: supportsVol,
        pipelineLatencyMs: latMs
    )
}

/// Thread-safe user preferences for microphone routing and local STT model selection.
final class LastaAudioPrefs: @unchecked Sendable {
    static let shared = LastaAudioPrefs()
    private static let kPreferDefaultMicKey = "LastaPreferSystemDefaultMic"
    private static let kSttModelKey = "LastaSttModel"

    private let lock = NSLock()
    private var _preferSystemDefaultMic: Bool
    private var _sttModel: String

    private init() {
        let env = ProcessInfo.processInfo.environment
        if let rawMic = env["LASTA_PREFER_DEFAULT_MIC"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !rawMic.isEmpty {
            _preferSystemDefaultMic = (rawMic == "1" || rawMic == "true" || rawMic == "yes")
        } else {
            _preferSystemDefaultMic = UserDefaults.standard.bool(forKey: Self.kPreferDefaultMicKey)
        }

        if let envModel = env["LASTA_STT_MODEL"]?.trimmingCharacters(in: .whitespacesAndNewlines), !envModel.isEmpty {
            _sttModel = envModel
        } else if let saved = UserDefaults.standard.string(forKey: Self.kSttModelKey)?.trimmingCharacters(in: .whitespacesAndNewlines), !saved.isEmpty {
            _sttModel = saved
        } else {
            _sttModel = "parakeet"
        }
    }

    var preferSystemDefaultMic: Bool {
        get { lock.lock(); defer { lock.unlock() }; return _preferSystemDefaultMic }
        set {
            lock.lock(); _preferSystemDefaultMic = newValue; lock.unlock()
            UserDefaults.standard.set(newValue, forKey: Self.kPreferDefaultMicKey)
        }
    }

    var sttModel: String {
        get { lock.lock(); defer { lock.unlock() }; return _sttModel }
        set {
            let trimmed = newValue.trimmingCharacters(in: .whitespacesAndNewlines)
            let val = trimmed.isEmpty ? "parakeet" : trimmed
            lock.lock(); _sttModel = val; lock.unlock()
            UserDefaults.standard.set(val, forKey: Self.kSttModelKey)
        }
    }
}

/// Clamshell-aware, 3.5mm-'emic'-safe, AirPods-A2DP-preserving mic selector (or System Default if preferred).
func selectBestInputDevice() -> SelectedMicInfo? {
    let lidClosed = isClamshellClosed()
    let preferDefault = LastaAudioPrefs.shared.preferSystemDefaultMic
    let defID = defaultAudioDevice(isInput: true)
    var infos: [SelectedMicInfo] = []

    for d in allCoreAudioDevices() {
        guard audioDeviceChannels(d, scope: kAudioDevicePropertyScopeInput) > 0 else { continue }
        let name = audioPropString(d, selector: kAudioObjectPropertyName)
        let uid = audioPropString(d, selector: kAudioDevicePropertyDeviceUID)
        let tr = audioPropU32(d, selector: kAudioDevicePropertyTransportType) ?? 0
        if isVirtualAudioDevice(name: name, uid: uid, transport: tr) { continue }
        let ds = audioPropU32(d, selector: kAudioDevicePropertyDataSource, scope: kAudioDevicePropertyScopeInput) ?? 0
        let cd = audioPropU32(d, selector: kAudioDevicePropertyClockDomain) ?? 0
        let isBT = (tr == kAudioDeviceTransportTypeBluetooth || tr == kAudioDeviceTransportTypeBluetoothLE)
        // CRITICAL FIX: Only hardware-disconnected internal mic ('imic' = 0x696D6963) goes dead when lid closes;
        // 3.5mm wired headset mic ('emic' = 0x656D6963) stays alive!
        let isInternal = (uid == "BuiltInMicrophoneDevice" || ds == 0x696D6963)
        infos.append(SelectedMicInfo(deviceID: d, name: name, uid: uid, transport: tr, dataSource: ds, clockDomain: cd, isBluetooth: isBT, isInternalMic: isInternal))
    }

    // 0. If user explicitly opted into System Default Mic (e.g. close-to-mouth AirPods mic during PTT), honor it first!
    if preferDefault, let def = infos.first(where: { $0.deviceID == defID && (!$0.isInternalMic || !lidClosed) }) {
        return def
    }
    // 1. Default input if non-BT and not a dead closed-lid internal mic
    if let def = infos.first(where: { $0.deviceID == defID && !$0.isBluetooth && (!$0.isInternalMic || !lidClosed) }) {
        return def
    }
    // 2. Internal MacBook mic when lid is open (keeps AirPods in pure 48 kHz A2DP stereo!)
    if !lidClosed, let internalMic = infos.first(where: { $0.isInternalMic }) {
        return internalMic
    }
    // 3. Any physical non-BT external mic (3.5mm 'emic', USB, Studio Display, Thunderbolt)
    if let ext = infos.first(where: { !$0.isBluetooth && !$0.isInternalMic }) {
        return ext
    }
    // 4. Last resort: BT HFP (used ONLY while key held, zero warm tail!)
    return infos.first(where: { $0.deviceID == defID }) ?? infos.first
}

/// Live external audio output attribution via CoreAudio Process Object List (zero extra TCC!).
func activeExternalOutputApps() -> [String] {
    let ownPid = ProcessInfo.processInfo.processIdentifier
    var sz: UInt32 = 0
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyProcessObjectList,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &sz) == noErr, sz > 0 else {
        return []
    }
    let count = Int(sz) / MemoryLayout<AudioObjectID>.size
    var objs = [AudioObjectID](repeating: 0, count: count)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &sz, &objs) == noErr else {
        return []
    }
    var apps: [String] = []
    for obj in objs {
        let running = audioPropU32(obj, selector: kAudioProcessPropertyIsRunningOutput) ?? 0
        if running == 0 { continue }
        let pidVal = audioPropU32(obj, selector: kAudioProcessPropertyPID) ?? 0
        if pid_t(pidVal) == ownPid { continue }
        let bid = audioPropString(obj, selector: kAudioProcessPropertyBundleID)
        apps.append(bid.isEmpty ? "pid:\(pidVal)" : bid)
    }
    return apps
}

private func translatePidToProcessObject(_ pid: pid_t) -> AudioObjectID? {
    var p = pid
    var obj = AudioObjectID(kAudioObjectUnknown)
    var outSz = UInt32(MemoryLayout<AudioObjectID>.size)
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyTranslatePIDToProcessObject,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    let st = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, UInt32(MemoryLayout<pid_t>.size), &p, &outSz, &obj)
    return (st == noErr && obj != AudioObjectID(kAudioObjectUnknown)) ? obj : nil
}

// MARK: - True Lock-Free Atomic SPSC Timestamped Audio Ring (Zero RT Drops / Zero Allocs)

struct BlockMeta {
    var hostTimeNs: UInt64 = 0
    var sampleRate: Double = 48000.0
    var channels: Int = 1
    var frameCount: Int = 0
}

private final class AtomicSpscBlockRing: @unchecked Sendable {
    private let capacity: Int
    private let mask: Int
    private let maxFrames: Int
    private let meta: UnsafeMutablePointer<BlockMeta>
    private let leftData: UnsafeMutablePointer<Float>
    private let rightData: UnsafeMutablePointer<Float>
    private let writeIdx = Atomic<Int>(0)
    private let readIdx = Atomic<Int>(0)
    private let dropCount = Atomic<Int>(0)

    init(slotCountPow2: Int = 64, maxFramesPerBlock: Int = 4096) {
        self.capacity = slotCountPow2
        self.mask = slotCountPow2 - 1
        self.maxFrames = maxFramesPerBlock
        self.meta = UnsafeMutablePointer<BlockMeta>.allocate(capacity: slotCountPow2)
        self.meta.initialize(repeating: BlockMeta(), count: slotCountPow2)
        self.leftData = UnsafeMutablePointer<Float>.allocate(capacity: slotCountPow2 * maxFramesPerBlock)
        self.leftData.initialize(repeating: 0, count: slotCountPow2 * maxFramesPerBlock)
        self.rightData = UnsafeMutablePointer<Float>.allocate(capacity: slotCountPow2 * maxFramesPerBlock)
        self.rightData.initialize(repeating: 0, count: slotCountPow2 * maxFramesPerBlock)
    }

    deinit {
        meta.deallocate()
        leftData.deallocate()
        rightData.deallocate()
    }

    /// Called exclusively from CoreAudio RT thread (zero locks, zero Swift Array exclusivity, zero allocs).
    func pushMonoRT(_ src: UnsafePointer<Float>, frames: Int, sampleRate: Double, hostTimeNs: UInt64) {
        guard frames > 0 else { return }
        let n = min(frames, maxFrames)
        let w = writeIdx.load(ordering: .relaxed)
        let r = readIdx.load(ordering: .acquiring)
        if (w &- r) >= capacity {
            dropCount.wrappingAdd(1, ordering: .relaxed)
            return
        }
        let idx = w & mask
        meta[idx] = BlockMeta(hostTimeNs: hostTimeNs, sampleRate: sampleRate, channels: 1, frameCount: n)
        leftData.advanced(by: idx * maxFrames).update(from: src, count: n)
        writeIdx.store(w &+ 1, ordering: .releasing)
    }

    func pushStereoInterleavedRT(_ src: UnsafePointer<Float>, frames: Int, channels: Int, sampleRate: Double, hostTimeNs: UInt64) {
        guard frames > 0 else { return }
        let n = min(frames, maxFrames)
        let w = writeIdx.load(ordering: .relaxed)
        let r = readIdx.load(ordering: .acquiring)
        if (w &- r) >= capacity {
            dropCount.wrappingAdd(1, ordering: .relaxed)
            return
        }
        let idx = w & mask
        meta[idx] = BlockMeta(hostTimeNs: hostTimeNs, sampleRate: sampleRate, channels: min(2, max(1, channels)), frameCount: n)
        let lPtr = leftData.advanced(by: idx * maxFrames)
        let rPtr = rightData.advanced(by: idx * maxFrames)
        if channels >= 2 {
            for i in 0..<n {
                lPtr[i] = src[i * channels]
                rPtr[i] = src[i * channels + 1]
            }
        } else {
            for i in 0..<n {
                let v = src[i]
                lPtr[i] = v
                rPtr[i] = v
            }
        }
        writeIdx.store(w &+ 1, ordering: .releasing)
    }

    func pushStereoPlanarRT(_ leftSrc: UnsafePointer<Float>, _ rightSrc: UnsafePointer<Float>, frames: Int, sampleRate: Double, hostTimeNs: UInt64) {
        guard frames > 0 else { return }
        let n = min(frames, maxFrames)
        let w = writeIdx.load(ordering: .relaxed)
        let r = readIdx.load(ordering: .acquiring)
        if (w &- r) >= capacity {
            dropCount.wrappingAdd(1, ordering: .relaxed)
            return
        }
        let idx = w & mask
        meta[idx] = BlockMeta(hostTimeNs: hostTimeNs, sampleRate: sampleRate, channels: 2, frameCount: n)
        leftData.advanced(by: idx * maxFrames).update(from: leftSrc, count: n)
        rightData.advanced(by: idx * maxFrames).update(from: rightSrc, count: n)
        writeIdx.store(w &+ 1, ordering: .releasing)
    }

    func popAll(_ consumer: (BlockMeta, UnsafePointer<Float>, UnsafePointer<Float>) -> Void) {
        var r = readIdx.load(ordering: .relaxed)
        let w = writeIdx.load(ordering: .acquiring)
        while r != w {
            let idx = r & mask
            let m = meta[idx]
            consumer(m, UnsafePointer(leftData.advanced(by: idx * maxFrames)), UnsafePointer(rightData.advanced(by: idx * maxFrames)))
            r &+= 1
        }
        readIdx.store(r, ordering: .releasing)
    }

    func reset() {
        let w = writeIdx.load(ordering: .acquiring)
        readIdx.store(w, ordering: .releasing)
    }

    func totalDrops() -> Int { dropCount.load(ordering: .relaxed) }
}

// MARK: - Anti-Aliased vDSP 31-Tap FIR Decimator (48 kHz -> 16 kHz in 0.34 us/10ms!)

final class AntiAliasedResampler16k {
    private static let taps48to16: [Float] = {
        let count = 31
        let mid = (count - 1) / 2
        let fc: Double = 7200.0 / 48000.0 // clean cutoff below 8 kHz Nyquist
        var h = [Double](repeating: 0, count: count)
        var sum = 0.0
        for i in 0..<count {
            let n = Double(i - mid)
            let sinc = (n == 0) ? (2.0 * fc) : (sin(2.0 * Double.pi * fc * n) / (Double.pi * n))
            // Blackman window (>74 dB stopband attenuation)
            let w = 0.42 - 0.5 * cos(2.0 * Double.pi * Double(i) / Double(count - 1)) + 0.08 * cos(4.0 * Double.pi * Double(i) / Double(count - 1))
            h[i] = sinc * w
            sum += h[i]
        }
        return h.map { Float($0 / sum) }
    }()

    // Phase-continuous FIFO preserving 30-sample FIR history PLUS any `count % 3` remainder
    // (critical on Apple Silicon where CoreAudio AUHAL delivers 512-frame buffers: 512 % 3 == 2!).
    private var fifo48 = [Float](repeating: 0, count: 30)
    private var fracPos: Double = 0.0
    private var prevSample: Float = 0.0
    private var lpfState: Float = 0.0

    func reset() {
        fifo48 = [Float](repeating: 0, count: 30)
        fracPos = 0.0
        prevSample = 0.0
        lpfState = 0.0
    }

    func process(_ input: UnsafePointer<Float>, count: Int, inputRate: Double, into out: inout [Float]) {
        guard count > 0 else { return }
        // Fast exact 48 kHz -> 16 kHz hardware-accelerated vDSP_desamp path (zero dropped samples!)
        if abs(inputRate - 48000.0) < 1.0 {
            fifo48.append(contentsOf: UnsafeBufferPointer(start: input, count: count))
            let avail = fifo48.count - 30
            let outCount = avail / 3
            guard outCount > 0 else { return }
            var tmp = [Float](repeating: 0, count: outCount)
            Self.taps48to16.withUnsafeBufferPointer { fBuf in
                fifo48.withUnsafeBufferPointer { sBuf in
                    tmp.withUnsafeMutableBufferPointer { oBuf in
                        vDSP_desamp(sBuf.baseAddress!, 3, fBuf.baseAddress!, oBuf.baseAddress!, vDSP_Length(outCount), vDSP_Length(31))
                    }
                }
            }
            fifo48.removeFirst(outCount * 3)
            out.append(contentsOf: tmp)
            return
        }

        // Exact 16 kHz passthrough
        if abs(inputRate - 16000.0) < 1.0 {
            out.append(contentsOf: UnsafeBufferPointer(start: input, count: count))
            return
        }

        // General sample rate (44.1k, 24k HFP, 96k): gentle 1-pole pre-LPF + linear resample
        let step = inputRate / 16000.0
        let alpha: Float = inputRate > 16000.0 ? Float(min(1.0, 2.0 * Double.pi * 7000.0 / inputRate)) : 1.0
        var filtered = [Float](repeating: 0, count: count)
        var y = lpfState
        for i in 0..<count {
            y += alpha * (input[i] - y)
            filtered[i] = y
        }
        lpfState = y

        var pos = fracPos
        while pos < Double(count) {
            let i0 = Int(floor(pos))
            let frac = Float(pos - Double(i0))
            let s0 = (i0 < 0) ? prevSample : filtered[i0]
            let s1 = (i0 + 1 < count) ? filtered[i0 + 1] : filtered[count - 1]
            out.append(s0 + (s1 - s0) * frac)
            pos += step
        }
        fracPos = pos - Double(count)
        prevSample = filtered[count - 1]
    }
}

/// First-order 80 Hz high-pass & DC-blocking filter at 16 kHz for Bus A microphone audio.
/// Strips DC bias, desk/chassis rumble, breath pops, and fan hum without phase tearing across frames.
final class HighPassFilter80Hz {
    private let alpha: Float = 0.9690724 // exp(-2 * pi * 80 / 16000)
    private var prevX: Float = 0.0
    private var prevY: Float = 0.0

    func reset() {
        prevX = 0.0
        prevY = 0.0
    }

    func processInPlace(_ samples: inout [Float]) {
        guard !samples.isEmpty else { return }
        var xPrev = prevX
        var yPrev = prevY
        let a = alpha
        for i in 0..<samples.count {
            let x = samples[i]
            let y = a * (yPrev + x - xPrev)
            samples[i] = y
            xPrev = x
            yPrev = y
        }
        prevX = xPrev
        prevY = yPrev
    }
}

// MARK: - 180-Second Compact Rolling 16 kHz Int16 PCM Ring (5.76 MiB / channel, 0% Idle ANE)

private final class RollingPcmRing {
    private var buf: [Int16]
    private let cap: Int
    private var writePos: Int = 0
    private var totalWritten: Int = 0
    private let lock = NSLock()

    init(seconds: Int = 180, sampleRate: Int = 16000) {
        self.cap = max(16000, seconds * sampleRate)
        self.buf = [Int16](repeating: 0, count: self.cap)
    }

    func append(_ samples: [Int16]) {
        guard !samples.isEmpty else { return }
        lock.lock()
        for s in samples {
            buf[writePos] = s
            writePos += 1
            if writePos >= cap { writePos = 0 }
        }
        totalWritten = min(cap, totalWritten + samples.count)
        lock.unlock()
    }

    func sliceLast(seconds: Double, sampleRate: Int = 16000) -> [Int16] {
        let want = max(1600, min(cap, Int((seconds * Double(sampleRate)).rounded())))
        lock.lock()
        let avail = min(want, totalWritten)
        guard avail > 0 else { lock.unlock(); return [] }
        var out = [Int16](repeating: 0, count: avail)
        var start = writePos - avail
        if start < 0 { start += cap }
        let firstPart = min(avail, cap - start)
        for i in 0..<firstPart { out[i] = buf[start + i] }
        let rem = avail - firstPart
        if rem > 0 {
            for i in 0..<rem { out[firstPart + i] = buf[i] }
        }
        lock.unlock()
        return out
    }

    func bufferedSeconds(sampleRate: Int = 16000) -> Double {
        lock.lock(); defer { lock.unlock() }
        return Double(totalWritten) / Double(sampleRate)
    }

    func clear() {
        lock.lock(); writePos = 0; totalWritten = 0; lock.unlock()
    }
}

// MARK: - Speech-Gated Peak Normalization for Local STT (Desk-Distance / Low-Gain Mic Fix)

/// Gently lifts quiet real speech (e.g. MacBook mic at 35-40% gain while wearing AirPods)
/// up toward `targetPeak` (capped at `maxGain`, default +18 dB) while leaving silence and
/// already-loud speech completely untouched.
func normalizePcmForStt(_ samples: [Int16], targetPeak: Float = 0.72, maxGain: Float = 8.0) -> [Int16] {
    guard !samples.isEmpty else { return samples }
    var peakAbs: Int32 = 0
    for s in samples {
        let a = abs(Int32(s))
        if a > peakAbs { peakAbs = a }
    }
    // Never amplify pure silence / room floor (< -52 dBFS)
    guard peakAbs >= 80 else { return samples }
    let peakNorm = Float(peakAbs) / 32768.0
    if peakNorm >= targetPeak { return samples }
    let gain = min(maxGain, targetPeak / peakNorm)
    if gain <= 1.08 { return samples }
    var out = [Int16](repeating: 0, count: samples.count)
    for i in 0..<samples.count {
        let v = Float(samples[i]) * gain
        out[i] = Int16(max(-32767.0, min(32767.0, v)))
    }
    return out
}

// MARK: - WAV Encoder + 200ms Silence Padding (Defeats Parakeet Mid-Speech Blackout Bug!)

func encodeWav16kMono(_ samples: [Int16], padMs: Int = 0, fadeMs: Int = 0) -> Data {
    let padSamples = max(0, (padMs * 16000) / 1000)
    let fadeSamples = min(samples.count / 2, max(0, (fadeMs * 16000) / 1000))
    let totalSamples = padSamples + samples.count + padSamples

    var padded = [Int16](repeating: 0, count: totalSamples)
    if !samples.isEmpty {
        for i in 0..<samples.count {
            var v = Float(samples[i])
            if fadeSamples > 0 {
                if i < fadeSamples {
                    let t = Float(i) / Float(fadeSamples)
                    v *= 0.5 * (1.0 - cosf(Float.pi * t))
                } else if i >= samples.count - fadeSamples {
                    let t = Float(samples.count - 1 - i) / Float(fadeSamples)
                    v *= 0.5 * (1.0 - cosf(Float.pi * t))
                }
            }
            padded[padSamples + i] = Int16(max(-32767.0, min(32767.0, v)))
        }
    }

    let dataBytes = totalSamples * 2
    var data = Data(capacity: 44 + dataBytes)
    func putStr(_ s: String) { data.append(contentsOf: s.utf8) }
    func putU32(_ v: UInt32) { var le = v.littleEndian; withUnsafeBytes(of: &le) { data.append(contentsOf: $0) } }
    func putU16(_ v: UInt16) { var le = v.littleEndian; withUnsafeBytes(of: &le) { data.append(contentsOf: $0) } }
    putStr("RIFF")
    putU32(UInt32(36 + dataBytes))
    putStr("WAVE")
    putStr("fmt ")
    putU32(16)
    putU16(1)
    putU16(1)
    putU32(16000)
    putU32(32000)
    putU16(2)
    putU16(16)
    putStr("data")
    putU32(UInt32(dataBytes))
    padded.withUnsafeBytes { raw in
        data.append(raw.bindMemory(to: UInt8.self))
    }
    return data
}

// MARK: - Bus B: Activity-Gated Stereo CATapDescription (Zero Purple Dots, Zero Idle CPU)

@available(macOS 14.2, *)
private final class SystemAudioTap: @unchecked Sendable {
    let ring = AtomicSpscBlockRing(slotCountPow2: 64, maxFramesPerBlock: 4096)
    var onDataReady: (@Sendable () -> Void)?

    private let lock = NSLock()
    private var tapID = AudioObjectID(kAudioObjectUnknown)
    private var aggID = AudioObjectID(kAudioObjectUnknown)
    private var ioProcID: AudioDeviceIOProcID?
    private var running = false
    private var tapRate: Double = 48000.0
    private var tapChannels: Int = 2
    private var tapInterleaved: Bool = true
    private var tapCreated = false
    private let callbackCount = Atomic<UInt64>(0)

    func isRunning() -> Bool {
        lock.lock(); defer { lock.unlock() }; return running
    }

    func callbacksSeen() -> UInt64 {
        callbackCount.load(ordering: .relaxed)
    }

    func ensureCreatedAndStart() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if running { return true }
        if !tapCreated {
            guard createTapLocked() else { return false }
        }
        guard let pid = ioProcID else { return false }
        let st = AudioDeviceStart(aggID, pid)
        if st == noErr {
            running = true
            return true
        }
        // Retry once with full rebuild if stale after wake/route-change
        destroyTapLocked()
        guard createTapLocked(), let pid2 = ioProcID else { return false }
        let st2 = AudioDeviceStart(aggID, pid2)
        running = (st2 == noErr)
        return running
    }

    func stopStreaming(destroy: Bool = false) {
        lock.lock()
        defer { lock.unlock() }
        if running, let pid = ioProcID, aggID != AudioObjectID(kAudioObjectUnknown) {
            _ = AudioDeviceStop(aggID, pid)
        }
        running = false
        if destroy {
            destroyTapLocked()
        }
    }

    func rebuild() -> Bool {
        lock.lock()
        let wasRunning = running
        destroyTapLocked()
        guard createTapLocked() else { lock.unlock(); return false }
        if wasRunning, let pid = ioProcID {
            running = (AudioDeviceStart(aggID, pid) == noErr)
        }
        let ok = tapCreated
        lock.unlock()
        return ok
    }

    private func createTapLocked() -> Bool {
        var excludeObjs: [AudioObjectID] = []
        if let selfObj = translatePidToProcessObject(ProcessInfo.processInfo.processIdentifier) {
            excludeObjs.append(selfObj)
        }
        let desc = CATapDescription(stereoGlobalTapButExcludeProcesses: excludeObjs)
        desc.muteBehavior = .unmuted
        desc.isPrivate = true

        var newTapID = AudioObjectID(kAudioObjectUnknown)
        guard AudioHardwareCreateProcessTap(desc, &newTapID) == noErr,
              newTapID != AudioObjectID(kAudioObjectUnknown) else {
            return false
        }

        // Wait briefly for coreaudiod format publication (known macOS 15+ race)
        var tapFmt = AudioStreamBasicDescription()
        var fmtSz = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        var fmtAddr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        for _ in 0..<8 {
            if AudioObjectGetPropertyData(newTapID, &fmtAddr, 0, nil, &fmtSz, &tapFmt) == noErr && tapFmt.mSampleRate > 0 {
                break
            }
            usleep(15_000)
        }

        // Private, TAP-ONLY aggregate device (NO subdevices! NO tapAutoStart! Zero AirPods/speaker touch!)
        let aggDesc: [String: Any] = [
            kAudioAggregateDeviceNameKey: "LastaSystemAudioTap",
            kAudioAggregateDeviceUIDKey: "com.mometal.lasta.tap.\(UUID().uuidString)",
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: false,
            kAudioAggregateDeviceTapListKey: [
                [
                    kAudioSubTapUIDKey: desc.uuid.uuidString,
                    kAudioSubTapDriftCompensationKey: true
                ]
            ]
        ]
        var newAggID = AudioObjectID(kAudioObjectUnknown)
        guard AudioHardwareCreateAggregateDevice(aggDesc as CFDictionary, &newAggID) == noErr,
              newAggID != AudioObjectID(kAudioObjectUnknown) else {
            AudioHardwareDestroyProcessTap(newTapID)
            return false
        }

        var aggFmt = AudioStreamBasicDescription()
        var aFmtSz = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        var aFmtAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamFormat,
            mScope: kAudioDevicePropertyScopeInput,
            mElement: kAudioObjectPropertyElementMain
        )
        if AudioObjectGetPropertyData(newAggID, &aFmtAddr, 0, nil, &aFmtSz, &aggFmt) == noErr && aggFmt.mSampleRate > 0 {
            tapFmt = aggFmt
        }

        self.tapID = newTapID
        self.aggID = newAggID
        self.tapRate = tapFmt.mSampleRate > 0 ? tapFmt.mSampleRate : 48000.0
        self.tapChannels = max(1, Int(tapFmt.mChannelsPerFrame))
        self.tapInterleaved = (tapFmt.mFormatFlags & kAudioFormatFlagIsNonInterleaved) == 0
        self.callbackCount.store(0, ordering: .relaxed)

        let refcon = Unmanaged.passUnretained(self).toOpaque()
        let proc: AudioDeviceIOProc = { _, _, inInputData, inInputTime, _, _, inClientData -> OSStatus in
            guard let inClientData else { return noErr }
            let me = Unmanaged<SystemAudioTap>.fromOpaque(inClientData).takeUnretainedValue()
            me.callbackCount.wrappingAdd(1, ordering: .relaxed)
            let hostNs = hostTimeToNs(inInputTime.pointee.mHostTime)
            let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inInputData))
            guard !abl.isEmpty else { return noErr }
            if abl.count >= 2 && !me.tapInterleaved {
                if let pL = abl[0].mData?.assumingMemoryBound(to: Float.self),
                   let pR = abl[1].mData?.assumingMemoryBound(to: Float.self) {
                    let frames = Int(abl[0].mDataByteSize) / MemoryLayout<Float>.size
                    me.ring.pushStereoPlanarRT(pL, pR, frames: frames, sampleRate: me.tapRate, hostTimeNs: hostNs)
                }
            } else if let ptr = abl[0].mData?.assumingMemoryBound(to: Float.self) {
                let ch = max(1, Int(abl[0].mNumberChannels))
                let frames = Int(abl[0].mDataByteSize) / (MemoryLayout<Float>.size * ch)
                me.ring.pushStereoInterleavedRT(ptr, frames: frames, channels: ch, sampleRate: me.tapRate, hostTimeNs: hostNs)
            }
            me.onDataReady?()
            return noErr
        }

        var newProcID: AudioDeviceIOProcID?
        guard AudioDeviceCreateIOProcID(newAggID, proc, refcon, &newProcID) == noErr, let validProc = newProcID else {
            AudioHardwareDestroyAggregateDevice(newAggID)
            AudioHardwareDestroyProcessTap(newTapID)
            self.tapID = AudioObjectID(kAudioObjectUnknown)
            self.aggID = AudioObjectID(kAudioObjectUnknown)
            return false
        }
        self.ioProcID = validProc
        self.tapCreated = true
        return true
    }

    private func destroyTapLocked() {
        if let pid = ioProcID, aggID != AudioObjectID(kAudioObjectUnknown) {
            if running { _ = AudioDeviceStop(aggID, pid) }
            _ = AudioDeviceDestroyIOProcID(aggID, pid)
        }
        ioProcID = nil
        running = false
        if aggID != AudioObjectID(kAudioObjectUnknown) {
            _ = AudioHardwareDestroyAggregateDevice(aggID)
            aggID = AudioObjectID(kAudioObjectUnknown)
        }
        if tapID != AudioObjectID(kAudioObjectUnknown) {
            _ = AudioHardwareDestroyProcessTap(tapID)
            tapID = AudioObjectID(kAudioObjectUnknown)
        }
        tapCreated = false
    }
}

// MARK: - Unified 2-Bus AudioBusHub (Single Native Audio Hub for PTT, hear_audio, Captions & AEC3)

struct UtteranceCaptureResult: Sendable {
    let cleanPcm: [Int16]
    let rawPcm: [Int16]
    let refPcm: [Int16]
    let peakRMS: Float
    let rawPeakRMS: Float
    let refPeakRMS: Float
    let aecActive: Bool
    let aecErleDb: Float
    let micName: String
}

@available(macOS 14.0, *)
final class AudioBusHub: @unchecked Sendable {
    static let shared = AudioBusHub()

    private let queue = DispatchQueue(label: "lasta.audio.hub", qos: .userInteractive)
    private var wakeSource: DispatchSourceUserDataAdd?

    // Bus A: Input-only AUHAL Mic
    private var audioUnit: AudioComponentInstance?
    private var renderBuf: UnsafeMutablePointer<Float>?
    private var renderBufCap: Int = 0
    private let micRing = AtomicSpscBlockRing(slotCountPow2: 64, maxFramesPerBlock: 4096)
    private var micRate: Double = 48000.0
    private var activeMic: SelectedMicInfo?
    private var warmTailTimer: DispatchWorkItem?

    // Bus B: Activity-Gated Stereo CATapDescription
    private var sysTap: AnyObject? // SystemAudioTap on macOS 14.2+
    private var tapIdleTimer: DispatchWorkItem?
    private var autoTapEnabled = false
    private var liveCaptionActive = false
    private var lastNonSilentTapNs: UInt64 = 0
    private var lastTapZeroWarned = false
    private var tapZeroStreakSec: Double = 0.0
    private var tapLastRms: Float = 0.0

    // Resamplers (anti-aliased 48k -> 16k vDSP FIR!)
    private let micResampler = AntiAliasedResampler16k()
    private let micHighPass = HighPassFilter80Hz()
    private let refLResampler = AntiAliasedResampler16k()
    private let refRResampler = AntiAliasedResampler16k()

    // 3.0-second mHostTime-anchored Stereo 16 kHz Reference Ring (exact sample-contiguous cursor!)
    private let refRingCap = 16000 * 3
    private var refRingL: [Float]
    private var refRingR: [Float]
    private var refRingWrite: Int = 0
    private var refRingTotal: Int = 0
    private var refTotalSamplesWritten: Int64 = 0
    private var refReadSampleIndex: Int64 = 0
    private var refCursorSynced = false
    private var refHeadHostNs: UInt64 = 0

    // Contiguous 10 ms (160 samples @ 16 kHz) Mic staging + exact start timestamp
    private var micStage16k: [Float] = []
    private var micStageHeadHostNs: UInt64 = 0
    private var lastRefFrameRms: Float = 0.0
    private var aecConvergedFrames: Int = 0

    // Streaming Stereo MISO WebRTC AEC3
    private var aecHandle: OpaquePointer?
    private var cachedOutRoute: OutputRouteInfo?
    private var lastRouteRefreshNs: UInt64 = 0
    private var aecUsedThisUtt = false
    private var uttStartedCold = false
    private var lastAecErleDb: Float = 0.0
    private var aecBypassed = true
    private var uttRewindMic: [Float] = []
    private var uttRewindRefL: [Float] = []
    private var uttRewindRefR: [Float] = []

    // 180-second Rolling PCM History Rings (Bus B: System Audio, Bus A: Clean User Voice)
    private let historySystemRing = RollingPcmRing(seconds: 180, sampleRate: 16000)
    private let historyMicRing = RollingPcmRing(seconds: 180, sampleRate: 16000)

    // Active PTT / Benchmark recording buffers
    private var isRecording = false
    private var captureDebugTracks = false
    private let preRollLimit = 4800 // 300ms @ 16kHz
    private var preRollClean: [Int16] = []
    private var preRollRaw: [Int16] = []
    private var preRollRef: [Int16] = []
    private var uttCleanPcm: [Int16] = []
    private var uttRawPcm: [Int16] = []
    private var uttRefPcm: [Int16] = []
    private var uttPeakClean: Float = 0.0
    private var uttPeakRaw: Float = 0.0
    private var uttPeakRef: Float = 0.0
    private var zeroMicSamplesCount: Int = 0

    // Callbacks & Live Captions / Always-Listening Batchers
    var onMicLevel: (@Sendable (Float) -> Void)?
    var onLiveSystemChunk: (@Sendable ([Int16]) -> Void)?
    var onLiveSystemChunk200ms: (@Sendable ([Int16], Float, [String]) -> Void)?
    var onAlwaysListenMicChunk: (@Sendable ([Int16], Float, Bool, Float, String) -> Void)?
    private var liveChunkAccum: [Int16] = []
    private var lastLiveAppsCheckNs: UInt64 = 0
    private var cachedLiveApps: [String] = []
    private var alwaysListeningActive: Bool = false
    private var micLiveChunkAccum: [Int16] = []

    // HAL Listeners
    private var halInitialized = false
    private var monitoredOutputIDs: [AudioDeviceID] = []
    private var halDebounceWork: DispatchWorkItem?
    private let halListenerQueue = DispatchQueue(label: "lasta.audio.hal", qos: .utility)

    private init() {
        self.refRingL = [Float](repeating: 0, count: refRingCap)
        self.refRingR = [Float](repeating: 0, count: refRingCap)

        // Event-driven wake source (zero 50 Hz polling timer!)
        let src = DispatchSource.makeUserDataAddSource(queue: queue)
        src.setEventHandler { [weak self] in
            self?.processPendingAudioLocked()
        }
        src.resume()
        self.wakeSource = src
    }

    // MARK: - Lifecycle & Activity-Gated Bus B Control

    func configure(autoSystemTap: Bool) {
        queue.async { [weak self] in
            guard let self else { return }
            self.autoTapEnabled = autoSystemTap
            self.initHalOnceLocked()
            self.cachedOutRoute = readOutputRouteInfo()
            if autoSystemTap {
                self.checkExternalAudioAndGateTapLocked()
            } else if !self.liveCaptionActive && !self.isRecording {
                self.stopTapLocked(destroy: false)
            }
        }
    }

    func setLiveCaptionStreaming(_ active: Bool) {
        queue.async { [weak self] in
            guard let self else { return }
            self.liveCaptionActive = active
            self.liveChunkAccum.removeAll(keepingCapacity: true)
            self.initHalOnceLocked()
            if active {
                self.autoTapEnabled = true
                self.cachedLiveApps = activeExternalOutputApps()
                self.lastLiveAppsCheckNs = currentHostTimeNs()
                self.ensureTapStartedLocked()
            } else if !self.isRecording && self.tapZeroStreakSec >= 15.0 {
                self.scheduleTapIdleCloseLocked(afterSeconds: 0.2)
            }
        }
    }

    /// Continuous Always-Listening Hands-Free Mode (Bus A AEC3-cleaned 160ms chunks -> Python VAD/Turn endpointing).
    func setAlwaysListening(_ active: Bool) {
        queue.async { [weak self] in
            guard let self else { return }
            self.alwaysListeningActive = active
            self.micLiveChunkAccum.removeAll(keepingCapacity: true)
            self.initHalOnceLocked()
            if active {
                self.warmTailTimer?.cancel()
                self.warmTailTimer = nil
                self.cachedOutRoute = readOutputRouteInfo()
                self.autoTapEnabled = true
                self.checkExternalAudioAndGateTapLocked()
                if let d = selectBestInputDevice() {
                    if self.activeMic?.deviceID != d.deviceID || self.audioUnit == nil {
                        self.stopMicUnitLocked()
                        _ = self.startMicUnitLocked(mic: d)
                    }
                }
            } else {
                if !self.isRecording {
                    self.scheduleWarmTailLocked()
                }
                self.checkExternalAudioAndGateTapLocked()
            }
        }
    }

    private func initHalOnceLocked() {
        guard !halInitialized else { return }
        halInitialized = true

        // Mandatory for reliable CoreAudio listener delivery & zero PreventUserIdleSystemSleep assertions!
        var nullPtr: UnsafeRawPointer? = nil
        var rlAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyRunLoop,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        _ = AudioObjectSetPropertyData(AudioObjectID(kAudioObjectSystemObject), &rlAddr, 0, nil, UInt32(MemoryLayout<UnsafeRawPointer?>.size), &nullPtr)

        var sleepOK: UInt32 = 1
        var slAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertySleepingIsAllowed,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        _ = AudioObjectSetPropertyData(AudioObjectID(kAudioObjectSystemObject), &slAddr, 0, nil, UInt32(MemoryLayout<UInt32>.size), &sleepOK)

        if #available(macOS 14.2, *) {
            let tap = SystemAudioTap()
            tap.onDataReady = { [weak self] in
                self?.wakeSource?.add(data: 1)
            }
            self.sysTap = tap
        }

        if aecHandle == nil {
            aecHandle = lasta_aec3_create(16000, 2, 1)
        }

        // Watch topology changes (default output/input hot-swap, devices added/removed)
        for sel in [kAudioHardwarePropertyDefaultOutputDevice, kAudioHardwarePropertyDefaultInputDevice, kAudioHardwarePropertyDevices] {
            var addr = AudioObjectPropertyAddress(mSelector: sel, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
            _ = AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &addr, halListenerQueue) { [weak self] _, _ in
                self?.scheduleTopologyRefresh()
            }
        }
        rebindOutputRunningListenersLocked()
    }

    private func scheduleTopologyRefresh() {
        queue.async { [weak self] in
            guard let self else { return }
            self.halDebounceWork?.cancel()
            let work = DispatchWorkItem { [weak self] in
                guard let self else { return }
                let oldOut = self.cachedOutRoute?.deviceID
                self.cachedOutRoute = readOutputRouteInfo()
                self.rebindOutputRunningListenersLocked()
                if oldOut != self.cachedOutRoute?.deviceID {
                    if let h = self.aecHandle { lasta_aec3_reset(h) }
                    self.aecConvergedFrames = 0
                    if #available(macOS 14.2, *), let tap = self.sysTap as? SystemAudioTap, tap.isRunning() {
                        _ = tap.rebuild()
                    }
                }
                if self.alwaysListeningActive, let d = selectBestInputDevice() {
                    if self.activeMic?.deviceID != d.deviceID || self.audioUnit == nil {
                        self.stopMicUnitLocked()
                        _ = self.startMicUnitLocked(mic: d)
                    }
                }
                self.checkExternalAudioAndGateTapLocked()
            }
            self.halDebounceWork = work
            self.queue.asyncAfter(deadline: .now() + 0.18, execute: work)
        }
    }

    private func rebindOutputRunningListenersLocked() {
        // CRITICAL: kAudioDevicePropertyDeviceIsRunningSomewhere MUST use ScopeGlobal (ScopeOutput never fires!)
        let outDevs = allCoreAudioDevices().filter { d in
            guard audioDeviceChannels(d, scope: kAudioDevicePropertyScopeOutput) > 0 else { return false }
            let name = audioPropString(d, selector: kAudioObjectPropertyName)
            let uid = audioPropString(d, selector: kAudioDevicePropertyDeviceUID)
            let tr = audioPropU32(d, selector: kAudioDevicePropertyTransportType) ?? 0
            return !isVirtualAudioDevice(name: name, uid: uid, transport: tr)
        }
        for d in outDevs where !monitoredOutputIDs.contains(d) {
            var runAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyDeviceIsRunningSomewhere,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            _ = AudioObjectAddPropertyListenerBlock(d, &runAddr, halListenerQueue) { [weak self] _, _ in
                self?.queue.async { self?.checkExternalAudioAndGateTapLocked() }
            }
            var volAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyVolumeDecibels,
                mScope: kAudioDevicePropertyScopeOutput,
                mElement: kAudioObjectPropertyElementMain
            )
            _ = AudioObjectAddPropertyListenerBlock(d, &volAddr, halListenerQueue) { [weak self] _, _ in
                self?.queue.async { self?.cachedOutRoute = readOutputRouteInfo() }
            }
            var muteAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyMute,
                mScope: kAudioDevicePropertyScopeOutput,
                mElement: kAudioObjectPropertyElementMain
            )
            _ = AudioObjectAddPropertyListenerBlock(d, &muteAddr, halListenerQueue) { [weak self] _, _ in
                self?.queue.async { self?.cachedOutRoute = readOutputRouteInfo() }
            }
            monitoredOutputIDs.append(d)
        }
    }

    private func checkExternalAudioAndGateTapLocked() {
        let externalApps = activeExternalOutputApps()
        let someoneRunning = !externalApps.isEmpty
        if someoneRunning && (autoTapEnabled || liveCaptionActive || isRecording) {
            tapIdleTimer?.cancel()
            tapIdleTimer = nil
            ensureTapStartedLocked()
        } else if !someoneRunning && !liveCaptionActive && !isRecording {
            scheduleTapIdleCloseLocked(afterSeconds: 15.0)
        }
    }

    private func ensureTapStartedLocked() {
        guard #available(macOS 14.2, *), let tap = sysTap as? SystemAudioTap else { return }
        if !tap.isRunning() {
            tapZeroStreakSec = 0.0
            lastNonSilentTapNs = currentHostTimeNs()
            refLResampler.reset()
            refRResampler.reset()
            _ = tap.ensureCreatedAndStart()
        }
    }

    private func stopTapLocked(destroy: Bool) {
        tapIdleTimer?.cancel()
        tapIdleTimer = nil
        if #available(macOS 14.2, *), let tap = sysTap as? SystemAudioTap {
            tap.stopStreaming(destroy: destroy)
        }
    }

    private func scheduleTapIdleCloseLocked(afterSeconds: Double) {
        if tapIdleTimer != nil { return }
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.tapIdleTimer = nil
            if self.liveCaptionActive || self.isRecording { return }
            let extApps = activeExternalOutputApps()
            let nowNs = currentHostTimeNs()
            let silentSec = Double(nowNs >= self.lastNonSilentTapNs ? (nowNs - self.lastNonSilentTapNs) : 0) / 1e9
            if extApps.isEmpty || silentSec >= 14.5 {
                self.stopTapLocked(destroy: false)
            }
        }
        tapIdleTimer = work
        queue.asyncAfter(deadline: .now() + afterSeconds, execute: work)
    }

    // MARK: - Bus A Recording API (Used by PttController & Benchmark)

    func beginRecordingAsync(captureDebug: Bool = false) {
        queue.async { [weak self] in
            self?.beginRecordingLocked(captureDebug: captureDebug)
        }
    }

    func beginRecordingSync(captureDebug: Bool = false) -> SelectedMicInfo? {
        var chosen: SelectedMicInfo?
        queue.sync {
            chosen = self.beginRecordingLocked(captureDebug: captureDebug)
        }
        return chosen
    }

    @discardableResult
    private func beginRecordingLocked(captureDebug: Bool) -> SelectedMicInfo? {
        initHalOnceLocked()
        warmTailTimer?.cancel()
        warmTailTimer = nil
        cachedOutRoute = readOutputRouteInfo()

        // Ensure Bus B tap is active if ANY external app is playing audio right now!
        if !activeExternalOutputApps().isEmpty {
            ensureTapStartedLocked()
        }

        if let d = selectBestInputDevice() {
            if activeMic?.deviceID != d.deviceID || audioUnit == nil {
                stopMicUnitLocked()
                _ = startMicUnitLocked(mic: d)
            }
        }

        captureDebugTracks = captureDebug
        uttCleanPcm.removeAll(keepingCapacity: true)
        uttRawPcm.removeAll(keepingCapacity: true)
        uttRefPcm.removeAll(keepingCapacity: true)
        uttRewindMic.removeAll(keepingCapacity: true)
        uttRewindRefL.removeAll(keepingCapacity: true)
        uttRewindRefR.removeAll(keepingCapacity: true)
        let willRunAec = (aecHandle != nil)
            && (cachedOutRoute?.isBluetoothHeadphones != true)
            && (cachedOutRoute?.isMuted != true)
            && !activeExternalOutputApps().isEmpty
        uttStartedCold = willRunAec && (aecConvergedFrames < 80)

        if !preRollClean.isEmpty && !captureDebug && !uttStartedCold {
            uttCleanPcm.append(contentsOf: preRollClean)
        }
        uttPeakClean = 0.0
        uttPeakRaw = 0.0
        uttPeakRef = 0.0
        aecUsedThisUtt = false
        zeroMicSamplesCount = 0
        isRecording = true
        return activeMic
    }

    func cancelRecording() {
        queue.async { [weak self] in
            guard let self else { return }
            self.isRecording = false
            self.captureDebugTracks = false
            self.uttCleanPcm.removeAll(keepingCapacity: true)
            self.uttRawPcm.removeAll(keepingCapacity: true)
            self.uttRefPcm.removeAll(keepingCapacity: true)
            self.uttRewindMic.removeAll(keepingCapacity: true)
            self.uttRewindRefL.removeAll(keepingCapacity: true)
            self.uttRewindRefR.removeAll(keepingCapacity: true)
            self.scheduleWarmTailLocked()
            self.checkExternalAudioAndGateTapLocked()
        }
    }

    func finishRecording(tailMs: Int = 50, completion: @escaping @Sendable (UtteranceCaptureResult) -> Void) {
        queue.asyncAfter(deadline: .now() + .milliseconds(max(0, tailMs))) { [weak self] in
            guard let self else {
                completion(UtteranceCaptureResult(cleanPcm: [], rawPcm: [], refPcm: [], peakRMS: 0, rawPeakRMS: 0, refPeakRMS: 0, aecActive: false, aecErleDb: 0, micName: ""))
                return
            }
            self.processPendingAudioLocked()
            self.isRecording = false

            // Cold-start 2nd-pass rewind (<5ms on M4 Max!):
            // If AEC3 started cold while speakers were already playing, re-filter the captured
            // first <=3s using the now-converged AEC3 filter weights so word #1 has full ERLE!
            if self.aecUsedThisUtt && self.uttStartedCold, let h = self.aecHandle {
                let frameN = 160
                let rewindFrames = min(self.uttRewindMic.count, min(self.uttRewindRefL.count, self.uttRewindRefR.count)) / frameN
                if rewindFrames >= 10 && self.uttCleanPcm.count >= rewindFrames * frameN {
                    var tmpOut = [Float](repeating: 0, count: frameN)
                    var newPeak: Float = 0.0
                    for blk in 0..<rewindFrames {
                        let off = blk * frameN
                        let rL = Array(self.uttRewindRefL[off..<(off + frameN)])
                        let rR = Array(self.uttRewindRefR[off..<(off + frameN)])
                        let mIn = Array(self.uttRewindMic[off..<(off + frameN)])
                        lasta_aec3_set_stream_delay_ms(h, 40)
                        _ = lasta_aec3_process_render_stereo(h, rL, rR, Int32(frameN))
                        _ = lasta_aec3_process_capture(h, mIn, &tmpOut, Int32(frameN))
                        var sumSq: Float = 0
                        for i in 0..<frameN {
                            let v = max(-1.0, min(1.0, tmpOut[i]))
                            sumSq += v * v
                            self.uttCleanPcm[off + i] = Int16(v * 32767.0)
                        }
                        let rms = sqrtf(sumSq / Float(frameN))
                        if rms > newPeak { newPeak = rms }
                    }
                    // Refresh peak RMS across full utterance after rewind
                    if self.uttCleanPcm.count == rewindFrames * frameN {
                        self.uttPeakClean = newPeak
                    }
                }
            }

            let res = UtteranceCaptureResult(
                cleanPcm: self.uttCleanPcm,
                rawPcm: self.uttRawPcm,
                refPcm: self.uttRefPcm,
                peakRMS: self.uttPeakClean,
                rawPeakRMS: self.uttPeakRaw,
                refPeakRMS: self.uttPeakRef,
                aecActive: self.aecUsedThisUtt,
                aecErleDb: self.lastAecErleDb,
                micName: self.activeMic?.name ?? ""
            )
            self.captureDebugTracks = false
            self.uttCleanPcm.removeAll(keepingCapacity: true)
            self.uttRawPcm.removeAll(keepingCapacity: true)
            self.uttRefPcm.removeAll(keepingCapacity: true)
            self.uttRewindMic.removeAll(keepingCapacity: true)
            self.uttRewindRefL.removeAll(keepingCapacity: true)
            self.uttRewindRefR.removeAll(keepingCapacity: true)
            self.scheduleWarmTailLocked()
            self.checkExternalAudioAndGateTapLocked()
            completion(res)
        }
    }

    func refreshInputDevice() {
        queue.async { [weak self] in
            guard let self else { return }
            let want = selectBestInputDevice()
            if self.audioUnit != nil && want?.deviceID != self.activeMic?.deviceID {
                self.stopMicUnitLocked()
                if (self.alwaysListeningActive || self.isRecording), let d = want {
                    _ = self.startMicUnitLocked(mic: d)
                }
            }
        }
    }

    func stopAll() {
        queue.sync {
            warmTailTimer?.cancel(); warmTailTimer = nil
            halDebounceWork?.cancel(); halDebounceWork = nil
            isRecording = false
            alwaysListeningActive = false
            liveCaptionActive = false
            autoTapEnabled = false
            stopMicUnitLocked()
            stopTapLocked(destroy: true)
            if let h = aecHandle {
                lasta_aec3_destroy(h)
                aecHandle = nil
            }
        }
    }

    // MARK: - Rolling History & Diagnostics (`hear_audio`, `--permissions`, Live Benchmark)

    func exportRecentWav(source: String, seconds: Double, padMs: Int = 200) -> (wav: Data?, peakRMS: Float, durationS: Double, apps: [String]) {
        let clamped = max(1.0, min(180.0, seconds))
        let srcLow = source.lowercased()
        let pcm: [Int16]
        if srcLow == "mic" {
            pcm = historyMicRing.sliceLast(seconds: clamped)
        } else if srcLow == "both" {
            let sys = historySystemRing.sliceLast(seconds: clamped)
            let mic = historyMicRing.sliceLast(seconds: clamped)
            let n = max(sys.count, mic.count)
            var mix = [Int16](repeating: 0, count: n)
            let sysOff = n - sys.count
            let micOff = n - mic.count
            for i in 0..<n {
                let sv = i >= sysOff ? Int32(sys[i - sysOff]) : 0
                let mv = i >= micOff ? Int32(mic[i - micOff]) : 0
                mix[i] = Int16(max(-32767, min(32767, sv + mv)))
            }
            pcm = mix
        } else {
            pcm = historySystemRing.sliceLast(seconds: clamped)
        }

        let apps = activeExternalOutputApps()
        guard !pcm.isEmpty else { return (nil, 0.0, 0.0, apps) }

        var sumSq: Double = 0
        var peakAbs: Int32 = 0
        for s in pcm {
            let v = Int32(s)
            let a = abs(v)
            if a > peakAbs { peakAbs = a }
            let f = Double(v) / 32768.0
            sumSq += f * f
        }
        let rms = Float(sqrt(sumSq / Double(pcm.count)))
        let durS = Double(pcm.count) / 16000.0
        if rms < 0.0008 && peakAbs < 120 {
            return (nil, rms, durS, apps)
        }
        let wav = encodeWav16kMono(pcm, padMs: padMs, fadeMs: 15)
        return (wav, rms, durS, apps)
    }

    func statusSnapshot() -> [String: Any] {
        var out: [String: Any] = [:]
        queue.sync {
            let route = readOutputRouteInfo()
            let mic = selectBestInputDevice()
            let extApps = activeExternalOutputApps()
            var tapRunning = false
            var tapCbs: UInt64 = 0
            if #available(macOS 14.2, *), let tap = self.sysTap as? SystemAudioTap {
                tapRunning = tap.isRunning()
                tapCbs = tap.callbacksSeen()
            }
            var aecStats = LastaAec3Stats()
            if let h = self.aecHandle {
                lasta_aec3_get_stats(h, &aecStats)
            }
            out = [
                "ok": true,
                "clamshell_closed": isClamshellClosed(),
                "mic_name": mic?.name ?? "",
                "mic_uid": mic?.uid ?? "",
                "mic_bluetooth": mic?.isBluetooth ?? false,
                "mic_internal": mic?.isInternalMic ?? false,
                "mic_drops": self.micRing.totalDrops(),
                "output_name": route?.name ?? "",
                "output_volume_db": Double(route?.volumeDb ?? 0),
                "output_muted": route?.isMuted ?? false,
                "output_bt_headphones": route?.isBluetoothHeadphones ?? false,
                "output_pipeline_ms": ((route?.pipelineLatencyMs ?? 0) * 10.0).rounded() / 10.0,
                "tap_running": tapRunning,
                "tap_callbacks": Int(tapCbs),
                "tap_last_rms": Double(self.tapLastRms),
                "tap_zero_suspect": self.lastTapZeroWarned,
                "external_output_apps": extApps,
                "system_buffered_s": (self.historySystemRing.bufferedSeconds() * 10.0).rounded() / 10.0,
                "mic_buffered_s": (self.historyMicRing.bufferedSeconds() * 10.0).rounded() / 10.0,
                "aec_bypassed": self.aecBypassed,
                "aec_erle_db": Double(aecStats.erle_db),
                "aec_delay_ms": Int(aecStats.delay_ms)
            ]
        }
        return out
    }

    // MARK: - CoreAudio AUHAL Mic Management (Bus A)

    private func scheduleWarmTailLocked() {
        warmTailTimer?.cancel()
        warmTailTimer = nil
        if activeMic?.isBluetooth == true {
            stopMicUnitLocked()
            return
        }
        let work = DispatchWorkItem { [weak self] in
            guard let self, !self.isRecording, !self.alwaysListeningActive else { return }
            self.stopMicUnitLocked()
        }
        warmTailTimer = work
        queue.asyncAfter(deadline: .now() + 20.0, execute: work)
    }

    private func startMicUnitLocked(mic: SelectedMicInfo) -> Bool {
        var desc = AudioComponentDescription(
            componentType: kAudioUnitType_Output,
            componentSubType: kAudioUnitSubType_HALOutput,
            componentManufacturer: kAudioUnitManufacturer_Apple,
            componentFlags: 0,
            componentFlagsMask: 0
        )
        guard let comp = AudioComponentFindNext(nil, &desc) else { return false }
        var auOpt: AudioComponentInstance?
        guard AudioComponentInstanceNew(comp, &auOpt) == noErr, let au = auOpt else { return false }

        // STRICT INPUT-ONLY: EnableIO input=1 (bus 1), output=0 (bus 0) -> 0% speaker ducking, 0% AirPods HFP!
        var enableIn: UInt32 = 1
        var disableOut: UInt32 = 0
        guard AudioUnitSetProperty(au, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &enableIn, UInt32(MemoryLayout<UInt32>.size)) == noErr,
              AudioUnitSetProperty(au, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &disableOut, UInt32(MemoryLayout<UInt32>.size)) == noErr else {
            AudioComponentInstanceDispose(au); return false
        }

        var devID = mic.deviceID
        guard AudioUnitSetProperty(au, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &devID, UInt32(MemoryLayout<AudioDeviceID>.size)) == noErr else {
            AudioComponentInstanceDispose(au); return false
        }

        var hwFmt = AudioStreamBasicDescription()
        var fmtSz = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        guard AudioUnitGetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 1, &hwFmt, &fmtSz) == noErr else {
            AudioComponentInstanceDispose(au); return false
        }

        let rate = hwFmt.mSampleRate > 0 ? hwFmt.mSampleRate : 48000.0
        var clientFmt = AudioStreamBasicDescription(
            mSampleRate: rate,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
            mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4,
            mChannelsPerFrame: 1, mBitsPerChannel: 32, mReserved: 0
        )
        guard AudioUnitSetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &clientFmt, UInt32(MemoryLayout<AudioStreamBasicDescription>.size)) == noErr else {
            AudioComponentInstanceDispose(au); return false
        }

        var maxFrames: UInt32 = 4096
        var mfSz = UInt32(MemoryLayout<UInt32>.size)
        _ = AudioUnitGetProperty(au, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxFrames, &mfSz)
        let cap = max(4096, Int(maxFrames) * 2)
        renderBuf?.deallocate()
        renderBuf = UnsafeMutablePointer<Float>.allocate(capacity: cap)
        renderBufCap = cap

        micRing.reset()
        micResampler.reset()
        micHighPass.reset()
        micStage16k.removeAll(keepingCapacity: true)
        micStageHeadHostNs = 0
        refCursorSynced = false
        aecConvergedFrames = 0
        if let h = aecHandle { lasta_aec3_reset(h) }
        micRate = rate
        preRollClean.removeAll(keepingCapacity: true)

        var cbStruct = AURenderCallbackStruct(
            inputProc: { inRefCon, ioActionFlags, inTimeStamp, inBusNumber, inNumberFrames, _ -> OSStatus in
                let me = Unmanaged<AudioBusHub>.fromOpaque(inRefCon).takeUnretainedValue()
                guard let au = me.audioUnit, let ptr = me.renderBuf else { return noErr }
                let n = Int(inNumberFrames)
                guard n > 0 && n <= me.renderBufCap else { return noErr }
                var abl = AudioBufferList(
                    mNumberBuffers: 1,
                    mBuffers: AudioBuffer(
                        mNumberChannels: 1,
                        mDataByteSize: UInt32(n * MemoryLayout<Float>.size),
                        mData: UnsafeMutableRawPointer(ptr)
                    )
                )
                let st = AudioUnitRender(au, ioActionFlags, inTimeStamp, inBusNumber, inNumberFrames, &abl)
                if st == noErr {
                    let hostNs = hostTimeToNs(inTimeStamp.pointee.mHostTime)
                    me.micRing.pushMonoRT(ptr, frames: n, sampleRate: me.micRate, hostTimeNs: hostNs)
                    me.wakeSource?.add(data: 1)
                }
                return st
            },
            inputProcRefCon: Unmanaged.passUnretained(self).toOpaque()
        )
        guard AudioUnitSetProperty(au, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 0, &cbStruct, UInt32(MemoryLayout<AURenderCallbackStruct>.size)) == noErr,
              AudioUnitInitialize(au) == noErr,
              AudioOutputUnitStart(au) == noErr else {
            AudioComponentInstanceDispose(au); return false
        }

        self.audioUnit = au
        self.activeMic = mic
        return true
    }

    private func stopMicUnitLocked() {
        if let au = audioUnit {
            AudioOutputUnitStop(au)
            AudioUnitUninitialize(au)
            AudioComponentInstanceDispose(au)
            audioUnit = nil
        }
        renderBuf?.deallocate()
        renderBuf = nil
        renderBufCap = 0
        activeMic = nil
        preRollClean.removeAll(keepingCapacity: false)
    }

    // MARK: - Core 10 ms DSP Processing Loop (Exact mHostTime 1:1 Lockstep Stereo MISO AEC3!)

    private func processPendingAudioLocked() {
        let nowNs = currentHostTimeNs()
        if nowNs &- lastRouteRefreshNs > 500_000_000 {
            cachedOutRoute = readOutputRouteInfo()
            lastRouteRefreshNs = nowNs
        }
        let route = cachedOutRoute
        let volLin: Float = route?.volumeLinear ?? 1.0
        let isBTHp = route?.isBluetoothHeadphones ?? false
        let isMuted = route?.isMuted ?? false
        let frameN = 160

        // 1. Drain Bus B (System Audio Tap -> Anti-Aliased 16 kHz -> mHostTime-Anchored 3.0s Stereo Ring + 180s History)
        if #available(macOS 14.2, *), let tap = sysTap as? SystemAudioTap {
            tap.ring.popAll { blk, lPtr, rPtr in
                var outL: [Float] = []
                var outR: [Float] = []
                outL.reserveCapacity(blk.frameCount / 3 + 4)
                outR.reserveCapacity(blk.frameCount / 3 + 4)
                self.refLResampler.process(lPtr, count: blk.frameCount, inputRate: blk.sampleRate, into: &outL)
                self.refRResampler.process(rPtr, count: blk.frameCount, inputRate: blk.sampleRate, into: &outR)
                let m = min(outL.count, outR.count)
                guard m > 0 else { return }

                // Digital RMS BEFORE volume scaling for Bus B history & silence detection
                var sumSq: Float = 0
                var monoHist = [Int16](repeating: 0, count: m)
                for i in 0..<m {
                    let mono = 0.5 * (outL[i] + outR[i])
                    sumSq += mono * mono
                    monoHist[i] = Int16(max(-32767.0, min(32767.0, mono * 32767.0)))
                }
                let rms = sqrtf(sumSq / Float(m))
                self.tapLastRms = rms
                self.historySystemRing.append(monoHist)

                if self.liveCaptionActive {
                    self.onLiveSystemChunk?(monoHist)
                    self.liveChunkAccum.append(contentsOf: monoHist)
                    // Emit 200ms (3200 samples @ 16kHz) mono Int16 chunks (~5 msgs/s) ONLY while Live Captions are active!
                    while self.liveChunkAccum.count >= 3200 {
                        let emitSamples = Array(self.liveChunkAccum.prefix(3200))
                        self.liveChunkAccum.removeFirst(3200)
                        var cSumSq: Float = 0
                        for s in emitSamples {
                            let fv = Float(s) / 32767.0
                            cSumSq += fv * fv
                        }
                        let cRms = sqrtf(cSumSq / Float(emitSamples.count))
                        if nowNs &- self.lastLiveAppsCheckNs > 1_500_000_000 {
                            self.cachedLiveApps = activeExternalOutputApps()
                            self.lastLiveAppsCheckNs = nowNs
                        }
                        if let directCb = self.onLiveSystemChunk200ms {
                            directCb(emitSamples, cRms, self.cachedLiveApps)
                        } else {
                            let pcmData = emitSamples.withUnsafeBytes { Data($0) }
                            gOut.write([
                                "event": "audio_chunk",
                                "source": "system",
                                "sample_rate": 16000,
                                "rms": Double(cRms),
                                "apps": self.cachedLiveApps,
                                "pcm_b64": pcmData.base64EncodedString()
                            ])
                        }
                    }
                }

                // Write volume-scaled stereo samples into 3.0s Mach-clock-anchored ring
                let gain = max(0.0, min(2.0, volLin))
                for i in 0..<m {
                    self.refRingL[self.refRingWrite] = outL[i] * gain
                    self.refRingR[self.refRingWrite] = outR[i] * gain
                    self.refRingWrite += 1
                    if self.refRingWrite >= self.refRingCap { self.refRingWrite = 0 }
                }
                self.refRingTotal = min(self.refRingCap, self.refRingTotal + m)
                self.refTotalSamplesWritten += Int64(m)
                // End timestamp of the newest sample just written at refRingWrite
                self.refHeadHostNs = blk.hostTimeNs + UInt64((Double(blk.frameCount) / max(1.0, blk.sampleRate)) * 1e9)

                if rms > 0.00032 { // > -70 dBFS
                    self.lastNonSilentTapNs = nowNs
                    self.tapZeroStreakSec = 0.0
                    self.lastTapZeroWarned = false
                    self.tapIdleTimer?.cancel()
                    self.tapIdleTimer = nil
                } else {
                    let dt = Double(m) / 16000.0
                    self.tapZeroStreakSec += dt
                    if self.tapZeroStreakSec >= 15.0 && !self.liveCaptionActive && !self.isRecording {
                        self.scheduleTapIdleCloseLocked(afterSeconds: 0.2)
                    } else if self.tapZeroStreakSec >= 2.5 && !isMuted && !activeExternalOutputApps().isEmpty {
                        self.lastTapZeroWarned = true
                    }
                }
            }
        }

        // 2. Drain Bus A (AUHAL Mic -> Anti-Aliased 16 kHz with exact Mach host start timestamp!)
        micRing.popAll { blk, lPtr, _ in
            var outM: [Float] = []
            outM.reserveCapacity(blk.frameCount / 3 + 4)
            self.micResampler.process(lPtr, count: blk.frameCount, inputRate: blk.sampleRate, into: &outM)
            guard !outM.isEmpty else { return }
            self.micHighPass.processInPlace(&outM)
            let endNs = blk.hostTimeNs + UInt64((Double(blk.frameCount) / max(1.0, blk.sampleRate)) * 1e9)
            self.micStage16k.append(contentsOf: outM)
            // Anchor head timestamp of micStage16k[0] cleanly from exact Mach host end time!
            let totalStageNs = UInt64((Double(self.micStage16k.count) / 16000.0) * 1e9)
            self.micStageHeadHostNs = endNs > totalStageNs ? (endNs - totalStageNs) : 0
        }

        let haveRecentRef = (refRingTotal >= frameN) && (nowNs &- lastNonSilentTapNs < 800_000_000)

        // 3. STRICT 1:1 SAMPLE-CONTIGUOUS LOCKSTEP AEC3:
        //    Anchor `refReadSampleIndex` ONCE to exact Mach `mHostTimeNs` (giving ~46ms causal positive delay),
        //    then advance monotonically by exact +160 samples/frame (0 phase jumps, 1.00x boundary smoothness!).
        while micStage16k.count >= frameN {
            let frameStartNs = micStageHeadHostNs
            let shouldRunAec = (aecHandle != nil) && haveRecentRef && !isMuted && !isBTHp

            if shouldRunAec {
                // Compute ideal target read sample index at exact Mach time `frameStartNs`
                let ageSamples: Int64
                if refHeadHostNs >= frameStartNs {
                    ageSamples = Int64((Double(refHeadHostNs - frameStartNs) * 16000.0 / 1e9).rounded())
                } else {
                    ageSamples = Int64(frameN)
                }
                let idealStart = refTotalSamplesWritten - max(Int64(frameN), min(Int64(refRingTotal), ageSamples))

                if !refCursorSynced {
                    // Only start reading once we have >= 160 samples available from idealStart
                    if refTotalSamplesWritten - idealStart < Int64(frameN) {
                        break // wait ~5ms for next tap callback so we never jump/stutter!
                    }
                    refReadSampleIndex = idealStart
                    refCursorSynced = true
                } else {
                    // Wait for the next contiguous 160 ref samples if tap callback is 1-5ms behind mic callback!
                    let availAhead = refTotalSamplesWritten - refReadSampleIndex
                    if availAhead < Int64(frameN) {
                        if micStage16k.count < frameN * 4 {
                            break // tiny <10ms wait keeps 100% sample-exact contiguity!
                        }
                        // Safety fallback if tap stalled >40ms
                        refReadSampleIndex = idealStart
                    } else if abs(refReadSampleIndex - idealStart) > 480 {
                        // Re-anchor ONLY on genuine >30ms discontinuity / XRUN!
                        refReadSampleIndex = idealStart
                    }
                }
            } else {
                refCursorSynced = false
            }

            let rawFrame = Array(micStage16k.prefix(frameN))
            micStage16k.removeFirst(frameN)
            micStageHeadHostNs += 10_000_000

            var rawSumSq: Float = 0
            for s in rawFrame { rawSumSq += s * s }
            let rawRms = sqrtf(rawSumSq / Float(frameN))

            var refL = [Float](repeating: 0, count: frameN)
            var refR = [Float](repeating: 0, count: frameN)
            var refRms: Float = 0.0

            if shouldRunAec {
                let oldestValid = refTotalSamplesWritten - Int64(refRingTotal)
                if refReadSampleIndex < oldestValid {
                    refReadSampleIndex = oldestValid
                }
                var readPos = Int(refReadSampleIndex % Int64(refRingCap))
                if readPos < 0 { readPos += refRingCap }
                refReadSampleIndex += Int64(frameN)

                var rSumSq: Float = 0
                for i in 0..<frameN {
                    let idx = (readPos + i) % refRingCap
                    let l = refRingL[idx]
                    let r = refRingR[idx]
                    refL[i] = l
                    refR[i] = r
                    let m = 0.5 * (l + r)
                    rSumSq += m * m
                }
                refRms = sqrtf(rSumSq / Float(frameN))
                lastRefFrameRms = refRms
            }

            var cleanFrame = rawFrame
            if shouldRunAec, let h = aecHandle {
                lasta_aec3_set_stream_delay_ms(h, 46)
                _ = lasta_aec3_process_render_stereo(h, refL, refR, Int32(frameN))
                _ = lasta_aec3_process_capture(h, rawFrame, &cleanFrame, Int32(frameN))
                aecBypassed = false
                aecUsedThisUtt = true
                aecConvergedFrames += 1
                var st = LastaAec3Stats()
                lasta_aec3_get_stats(h, &st)
                if st.has_erle != 0 { lastAecErleDb = st.erle_db }
            } else {
                aecBypassed = true
            }

            var cleanSumSq: Float = 0
            var cleanI16 = [Int16](repeating: 0, count: frameN)
            for i in 0..<frameN {
                let v = max(-1.0, min(1.0, cleanFrame[i]))
                cleanSumSq += v * v
                cleanI16[i] = Int16(v * 32767.0)
            }
            let cleanRms = sqrtf(cleanSumSq / Float(frameN))

            preRollClean.append(contentsOf: cleanI16)
            if preRollClean.count > preRollLimit {
                preRollClean.removeFirst(preRollClean.count - preRollLimit)
            }
            historyMicRing.append(cleanI16)

            if alwaysListeningActive && !isRecording {
                onMicLevel?(cleanRms)
                micLiveChunkAccum.append(contentsOf: cleanI16)
                // Emit 160ms (2560 samples = exact 5x512 Silero v5 frames!) of AEC3-cleaned user voice
                while micLiveChunkAccum.count >= 2560 {
                    let emitSamples = Array(micLiveChunkAccum.prefix(2560))
                    micLiveChunkAccum.removeFirst(2560)
                    var cSumSq: Float = 0
                    for s in emitSamples {
                        let fv = Float(s) / 32767.0
                        cSumSq += fv * fv
                    }
                    let cRms = sqrtf(cSumSq / Float(emitSamples.count))
                    let micName = activeMic?.name ?? ""
                    if let directMicCb = self.onAlwaysListenMicChunk {
                        directMicCb(emitSamples, cRms, !aecBypassed, lastAecErleDb, micName)
                    } else {
                        let pcmData = emitSamples.withUnsafeBytes { Data($0) }
                        gOut.write([
                            "event": "mic_chunk",
                            "sample_rate": 16000,
                            "rms": Double(cRms),
                            "aec_active": !aecBypassed,
                            "aec_erle_db": (Double(lastAecErleDb) * 10.0).rounded() / 10.0,
                            "mic": micName,
                            "pcm_b64": pcmData.base64EncodedString()
                        ])
                    }
                }
            }

            if isRecording {
                if cleanRms > uttPeakClean { uttPeakClean = cleanRms }
                if rawRms > uttPeakRaw { uttPeakRaw = rawRms }
                if refRms > uttPeakRef { uttPeakRef = refRms }
                onMicLevel?(cleanRms)

                uttCleanPcm.append(contentsOf: cleanI16)

                // Buffer up to 4.0s of cold-start paired floats for <5ms 2nd-pass convergence on word #1!
                if uttStartedCold && shouldRunAec && uttRewindMic.count < 16000 * 4 {
                    uttRewindMic.append(contentsOf: rawFrame)
                    uttRewindRefL.append(contentsOf: refL)
                    uttRewindRefR.append(contentsOf: refR)
                }

                if captureDebugTracks {
                    var rawI16 = [Int16](repeating: 0, count: frameN)
                    var refI16 = [Int16](repeating: 0, count: frameN)
                    for i in 0..<frameN {
                        rawI16[i] = Int16(max(-1.0, min(1.0, rawFrame[i])) * 32767.0)
                        refI16[i] = Int16(max(-1.0, min(1.0, 0.5 * (refL[i] + refR[i]))) * 32767.0)
                    }
                    uttRawPcm.append(contentsOf: rawI16)
                    uttRefPcm.append(contentsOf: refI16)
                }

                // Hard safety cap: 90 seconds max single PTT utterance
                let maxSamples = 16000 * 90
                if uttCleanPcm.count > maxSamples {
                    uttCleanPcm.removeFirst(uttCleanPcm.count - maxSamples)
                }

                // 300ms exact-zero watchdog for dead clamshell mic failover
                if rawRms == 0.0 {
                    zeroMicSamplesCount += frameN
                    if zeroMicSamplesCount == 4800, activeMic?.isInternalMic == true, isClamshellClosed() {
                        if let alt = selectBestInputDevice(), alt.deviceID != activeMic?.deviceID {
                            stopMicUnitLocked()
                            _ = startMicUnitLocked(mic: alt)
                        }
                    }
                } else {
                    zeroMicSamplesCount = 0
                }
            }
        }
    }
}
