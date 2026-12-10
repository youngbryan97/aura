import AppKit
import CoreGraphics
import CryptoKit
import Darwin
import Foundation
import ScreenCaptureKit
import WebKit

private let nativeBridgeFlag = "--native-desktop-bridge"
private let auraShowPrimaryWindowNotification = Notification.Name(
    "com.aura.desktop.show-primary-window"
)

private func bridgeJSON(_ payload: [String: Any], status: Int32 = 0) -> Never {
    let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":false,\"error\":\"json_encoding_failed\"}".utf8)
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data("\n".utf8))
    Darwin.exit(status)
}

private func bridgeNumber(_ payload: [String: Any], _ key: String, default fallback: Double = 0) -> Double {
    if let value = payload[key] as? NSNumber { return value.doubleValue }
    if let value = payload[key] as? Double { return value }
    if let value = payload[key] as? Int { return Double(value) }
    return fallback
}

/// A point a request names, or nil where it names none.
private func bridgePoint(_ payload: [String: Any], _ x: String, _ y: String) -> CGPoint? {
    guard payload[x] != nil, payload[y] != nil else { return nil }
    return CGPoint(x: bridgeNumber(payload, x), y: bridgeNumber(payload, y))
}

private func bridgeKeyCode(_ key: String) -> CGKeyCode? {
    let mapping: [String: CGKeyCode] = [
        "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7,
        "c": 8, "v": 9, "b": 11, "q": 12, "w": 13, "e": 14, "r": 15,
        "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22,
        "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29,
        "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "return": 36,
        "enter": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42,
        ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49,
        "`": 50, "backspace": 51, "delete": 51, "escape": 53, "esc": 53,
        "left": 123, "right": 124, "down": 125, "up": 126,
    ]
    return mapping[key.lowercased()]
}

private func bridgeModifierFlags(_ keys: [String]) -> CGEventFlags {
    var flags: CGEventFlags = []
    for key in keys.map({ $0.lowercased() }) {
        switch key {
        case "command", "cmd": flags.insert(.maskCommand)
        case "control", "ctrl": flags.insert(.maskControl)
        case "option", "alt": flags.insert(.maskAlternate)
        case "shift": flags.insert(.maskShift)
        default: break
        }
    }
    return flags
}

private func bridgePostKey(_ key: String, flags: CGEventFlags = []) -> Bool {
    guard let keyCode = bridgeKeyCode(key),
          let down = CGEvent(keyboardEventSource: nil, virtualKey: keyCode, keyDown: true),
          let up = CGEvent(keyboardEventSource: nil, virtualKey: keyCode, keyDown: false) else {
        return false
    }
    down.flags = flags
    up.flags = flags
    down.post(tap: .cghidEventTap)
    up.post(tap: .cghidEventTap)
    return true
}

private func bridgeAutomationProbe() -> [String: Any] {
    let source = """
    tell application "System Events"
        set frontName to name of first application process whose frontmost is true
        return frontName
    end tell
    """
    var errorInfo: NSDictionary?
    guard let script = NSAppleScript(source: source) else {
        return ["automation": false, "frontmost_app": "", "automation_error": "script_compile_failed"]
    }
    let descriptor = script.executeAndReturnError(&errorInfo)
    if let errorInfo {
        let message = String(describing: errorInfo)
        return [
            "automation": false,
            "frontmost_app": "",
            "automation_error": message.prefix(240),
        ]
    }
    return [
        "automation": true,
        "frontmost_app": descriptor.stringValue ?? "",
    ]
}

private struct BridgeForegroundApplication {
    let name: String
    let bundleIdentifier: String
    let processIdentifier: pid_t

    var receipt: [String: Any] {
        [
            "app": name,
            "bundle_identifier": bundleIdentifier,
            "process_identifier": Int(processIdentifier),
        ]
    }
}

private func bridgeForegroundApplication() -> BridgeForegroundApplication? {
    guard let app = NSWorkspace.shared.frontmostApplication else { return nil }
    return BridgeForegroundApplication(
        name: app.localizedName ?? "",
        bundleIdentifier: app.bundleIdentifier ?? "",
        processIdentifier: app.processIdentifier
    )
}

private func bridgeInteractiveSessionUnavailable(
    _ foreground: BridgeForegroundApplication? = bridgeForegroundApplication()
) -> Bool {
    foreground?.bundleIdentifier == "com.apple.loginwindow"
}

/// Refuse an input effect when the caller named a target that does not own the
/// foreground at the instant the effect would be emitted. Keyboard and pointer
/// events have no intrinsic application address; a successful CGEvent post is
/// not evidence that the intended application received it.
private func bridgeExpectedForegroundRefusal(_ payload: [String: Any]) -> [String: Any]? {
    let expectedBundle = String(
        describing: payload["expected_frontmost_bundle_identifier"] ?? ""
    ).trimmingCharacters(in: .whitespacesAndNewlines)
    let expectedName = String(
        describing: payload["expected_frontmost_app"] ?? ""
    ).trimmingCharacters(in: .whitespacesAndNewlines)
    let expectedPID = Int(bridgeNumber(
        payload,
        "expected_frontmost_process_identifier",
        default: 0
    ))
    guard !expectedBundle.isEmpty || !expectedName.isEmpty || expectedPID > 0 else {
        return nil
    }
    guard let foreground = bridgeForegroundApplication() else {
        return [
            "ok": false,
            "error": "foreground_identity_unavailable",
            "expected_bundle_identifier": expectedBundle,
            "expected_app": expectedName,
            "expected_process_identifier": expectedPID,
        ]
    }
    if bridgeInteractiveSessionUnavailable(foreground) {
        return [
            "ok": false,
            "error": "interactive_session_unavailable",
            "session_locked": true,
            "foreground": foreground.receipt,
        ]
    }
    let bundleMatches = expectedBundle.isEmpty
        || foreground.bundleIdentifier.caseInsensitiveCompare(expectedBundle) == .orderedSame
    let pidMatches = expectedPID <= 0 || Int(foreground.processIdentifier) == expectedPID
    let foldedExpectedName = expectedName.folding(
        options: [.caseInsensitive, .diacriticInsensitive],
        locale: .current
    )
    let foldedObservedName = foreground.name.folding(
        options: [.caseInsensitive, .diacriticInsensitive],
        locale: .current
    )
    let nameMatches = expectedName.isEmpty
        || foldedObservedName == foldedExpectedName
        || foldedObservedName.contains(foldedExpectedName)
        || foldedExpectedName.contains(foldedObservedName)
    guard bundleMatches && pidMatches && nameMatches else {
        return [
            "ok": false,
            "error": "target_not_frontmost",
            "expected_bundle_identifier": expectedBundle,
            "expected_app": expectedName,
            "expected_process_identifier": expectedPID,
            "foreground": foreground.receipt,
        ]
    }
    return nil
}

private func bridgeActivateApplication(_ payload: [String: Any]) -> ([String: Any], Int32) {
    let requestedBundle = String(
        describing: payload["bundle_identifier"] ?? ""
    ).trimmingCharacters(in: .whitespacesAndNewlines)
    let requestedName = String(
        describing: payload["app"] ?? ""
    ).trimmingCharacters(in: .whitespacesAndNewlines)
    let requestedPID = Int(bridgeNumber(payload, "process_identifier", default: 0))
    guard !requestedBundle.isEmpty || !requestedName.isEmpty || requestedPID > 0 else {
        return (["ok": false, "error": "application_identity_required"], 2)
    }

    let initialForeground = bridgeForegroundApplication()
    if bridgeInteractiveSessionUnavailable(initialForeground) {
        return ([
            "ok": false,
            "error": "interactive_session_unavailable",
            "session_locked": true,
            "foreground": initialForeground?.receipt ?? [:],
        ], 2)
    }

    let foldedRequestedName = requestedName.folding(
        options: [.caseInsensitive, .diacriticInsensitive],
        locale: .current
    )
    let candidates = NSWorkspace.shared.runningApplications.filter { app in
        if requestedPID > 0 && Int(app.processIdentifier) != requestedPID { return false }
        if !requestedBundle.isEmpty
            && (app.bundleIdentifier ?? "").caseInsensitiveCompare(requestedBundle) != .orderedSame {
            return false
        }
        if !requestedName.isEmpty {
            let observed = (app.localizedName ?? "").folding(
                options: [.caseInsensitive, .diacriticInsensitive],
                locale: .current
            )
            if observed != foldedRequestedName
                && !observed.contains(foldedRequestedName)
                && !foldedRequestedName.contains(observed) {
                return false
            }
        }
        return true
    }
    guard let target = candidates.first else {
        return ([
            "ok": false,
            "error": "application_not_running",
            "bundle_identifier": requestedBundle,
            "app": requestedName,
            "process_identifier": requestedPID,
        ], 2)
    }

    target.unhide()
    if (target.bundleIdentifier ?? "") == "com.aura.desktop" {
        DistributedNotificationCenter.default().postNotificationName(
            auraShowPrimaryWindowNotification,
            object: nil,
            userInfo: ["target_pid": target.processIdentifier],
            deliverImmediately: true
        )
    }
    let activationAccepted = target.activate(options: [.activateAllWindows])
    let deadline = Date().addingTimeInterval(2.0)
    var observed = bridgeForegroundApplication()
    while Date() < deadline && observed?.processIdentifier != target.processIdentifier {
        Thread.sleep(forTimeInterval: 0.025)
        observed = bridgeForegroundApplication()
        if bridgeInteractiveSessionUnavailable(observed) { break }
    }
    guard observed?.processIdentifier == target.processIdentifier else {
        return ([
            "ok": false,
            "error": bridgeInteractiveSessionUnavailable(observed)
                ? "interactive_session_unavailable"
                : "application_activation_not_observed",
            "activation_accepted": activationAccepted,
            "session_locked": bridgeInteractiveSessionUnavailable(observed),
            "target": [
                "app": target.localizedName ?? "",
                "bundle_identifier": target.bundleIdentifier ?? "",
                "process_identifier": Int(target.processIdentifier),
            ],
            "foreground": observed?.receipt ?? [:],
        ], 2)
    }
    return ([
        "ok": true,
        "activation_accepted": activationAccepted,
        "target": observed?.receipt ?? [:],
        "foreground_verified": true,
    ], 0)
}

private let bridgeScreenCapturePolicySchema = "aura.security.screen_capture_privacy_policy.v1"

private struct BridgeScreenCapturePrivacyPolicyFile: Decodable {
    let schema: String
    let privateWindowMarkers: [String]
    let privateApps: [String]
    let privateBrowsingApps: [String]

    enum CodingKeys: String, CodingKey {
        case schema
        case privateWindowMarkers = "private_window_markers"
        case privateApps = "private_apps"
        case privateBrowsingApps = "private_browsing_apps"
    }
}

private struct BridgeScreenCapturePrivacyPolicy {
    let privateWindowMarkers: [String]
    let privateApps: Set<String>
    let privateBrowsingApps: Set<String>
}

private struct BridgeScreenCaptureAdmission {
    let allowed: Bool
    let reason: String
    let contextKnown: Bool

    var receipt: [String: Any] {
        [
            "schema": "aura.security.screen_capture_admission.v1",
            "allowed": allowed,
            "reason": reason,
            "context_known": contextKnown,
            "authority": "resident_bridge",
        ]
    }
}

private struct BridgeForegroundWindowContext {
    let appName: String
    let processIdentifier: pid_t
    let title: String
    let windowID: CGWindowID
    let bounds: CGRect
    let windows: [[String: Any]]
}

private let bridgeFrameSequenceLock = NSLock()
private var bridgeFrameSequence: UInt64 = 0

private func nextBridgeFrameSequence() -> UInt64 {
    bridgeFrameSequenceLock.lock()
    defer { bridgeFrameSequenceLock.unlock() }
    bridgeFrameSequence &+= 1
    return bridgeFrameSequence
}

private func bridgeScreenSessionLocked() -> Bool {
    guard let session = CGSessionCopyCurrentDictionary() as? [String: Any] else {
        // A missing session dictionary cannot authorize pixels from whatever
        // may be behind loginwindow or a fast-user-switch boundary.
        return true
    }
    if let locked = session["CGSSessionScreenIsLocked"] as? NSNumber,
       locked.boolValue {
        return true
    }

    // macOS omits CGSSessionScreenIsLocked while an ordinary session is
    // unlocked. Positive console ownership and completed-login evidence are
    // therefore the authority to proceed; either missing signal still fails
    // closed. Treating the absent lock key itself as locked made the resident
    // privacy bridge permanently return foreground_unknown on every healthy
    // desktop session.
    guard let onConsole = session["kCGSSessionOnConsoleKey"] as? NSNumber,
          onConsole.boolValue,
          let loginDone = session["kCGSessionLoginDoneKey"] as? NSNumber,
          loginDone.boolValue else {
        return true
    }
    return false
}

private func bridgeForegroundWindowContext() -> BridgeForegroundWindowContext? {
    guard !bridgeScreenSessionLocked() else {
        return nil
    }
    guard let application = NSWorkspace.shared.frontmostApplication else {
        return nil
    }
    let appName = (application.localizedName ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines)
    guard !appName.isEmpty else {
        return nil
    }

    let options: CGWindowListOption = [.optionOnScreenOnly, .excludeDesktopElements]
    let windows = CGWindowListCopyWindowInfo(options, kCGNullWindowID)
        as? [[String: Any]] ?? []
    func visibleWindow(
        ownedBy requestedPID: pid_t? = nil
    ) -> (appName: String, processIdentifier: pid_t, title: String, windowID: CGWindowID, bounds: CGRect)? {
        for window in windows {
        let ownerPID = (window[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value ?? 0
        let layer = (window[kCGWindowLayer as String] as? NSNumber)?.intValue ?? 0
            guard layer == 0, ownerPID > 0 else { continue }
            if let requestedPID, ownerPID != requestedPID { continue }
            if requestedPID == nil {
                guard let ownerApplication = NSRunningApplication(
                    processIdentifier: ownerPID
                ), ownerApplication.activationPolicy == .regular else {
                    continue
                }
            }
            let windowID = (window[kCGWindowNumber as String] as? NSNumber)?.uint32Value ?? 0
            guard windowID != 0,
                  let rawBounds = window[kCGWindowBounds as String] as? [String: Any],
                  let bounds = CGRect(
                      dictionaryRepresentation: rawBounds as CFDictionary
                  ), bounds.width > 1, bounds.height > 1 else {
                continue
            }
            let title = (window[kCGWindowName as String] as? String ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let ownerName = (window[kCGWindowOwnerName as String] as? String ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let resolvedName = NSRunningApplication(processIdentifier: ownerPID)?
                .localizedName?.trimmingCharacters(in: .whitespacesAndNewlines)
                ?? ownerName
            guard !resolvedName.isEmpty else { continue }
            return (resolvedName, ownerPID, title, windowID, bounds)
        }
        return nil
    }

    // NSWorkspace can transiently report a menu-only or system process as
    // frontmost. In that case the front-to-back CoreGraphics order supplies
    // the actual topmost regular application window.
    guard let selected = visibleWindow(ownedBy: application.processIdentifier)
        ?? visibleWindow() else {
        return nil
    }
    return BridgeForegroundWindowContext(
        appName: selected.appName.isEmpty ? appName : selected.appName,
        processIdentifier: selected.processIdentifier,
        title: selected.title,
        windowID: selected.windowID,
        bounds: selected.bounds,
        windows: windows
    )
}

private let bridgeScreenCapturePrivacyPolicy: BridgeScreenCapturePrivacyPolicy? = {
    guard let resource = Bundle.main.url(
        forResource: "screen_capture_privacy_policy",
        withExtension: "json"
    ), let data = try? Data(contentsOf: resource),
       let decoded = try? JSONDecoder().decode(
           BridgeScreenCapturePrivacyPolicyFile.self,
           from: data
       ), decoded.schema == bridgeScreenCapturePolicySchema else {
        return nil
    }

    func normalized(_ values: [String]) -> [String]? {
        let result = values.map {
            $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        }
        guard !result.isEmpty,
              !result.contains(where: { $0.isEmpty }),
              Set(result).count == result.count else {
            return nil
        }
        return result
    }

    guard let markers = normalized(decoded.privateWindowMarkers),
          let privateApps = normalized(decoded.privateApps),
          let privateBrowsingApps = normalized(decoded.privateBrowsingApps) else {
        return nil
    }
    return BridgeScreenCapturePrivacyPolicy(
        privateWindowMarkers: markers,
        privateApps: Set(privateApps),
        privateBrowsingApps: Set(privateBrowsingApps)
    )
}()

private func bridgeScreenCaptureAdmission(
    context suppliedContext: BridgeForegroundWindowContext? = nil
) -> BridgeScreenCaptureAdmission {
    // A locked or switched-away session is an intentional no-read state, not
    // evidence that the capture backend failed. Preserve that distinction in
    // the signed receipt before attempting to resolve window metadata.
    if bridgeScreenSessionLocked() {
        return BridgeScreenCaptureAdmission(
            allowed: false,
            reason: "session_locked",
            contextKnown: false
        )
    }
    guard let policy = bridgeScreenCapturePrivacyPolicy else {
        return BridgeScreenCaptureAdmission(
            allowed: false,
            reason: "policy_unavailable",
            contextKnown: false
        )
    }
    guard let context = suppliedContext ?? bridgeForegroundWindowContext() else {
        return BridgeScreenCaptureAdmission(
            allowed: false,
            reason: "foreground_unknown",
            contextKnown: false
        )
    }
    let loweredApp = context.appName.lowercased()
    for window in context.windows {
        let layer = (window[kCGWindowLayer as String] as? NSNumber)?.intValue ?? 0
        guard layer == 0 else { continue }
        let ownerPID = (window[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value ?? 0
        let owner = (window[kCGWindowOwnerName as String] as? String ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let windowTitle = (window[kCGWindowName as String] as? String ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let loweredOwner = owner.lowercased()
        let combined = "\(owner) \(windowTitle)".lowercased()
        if policy.privateApps.contains(loweredOwner)
            || policy.privateWindowMarkers.contains(where: combined.contains) {
            return BridgeScreenCaptureAdmission(
                allowed: false,
                reason: ownerPID == context.processIdentifier
                    ? "private_foreground"
                    : "private_visible",
                contextKnown: true
            )
        }
        if policy.privateBrowsingApps.contains(loweredOwner) && windowTitle.isEmpty {
            return BridgeScreenCaptureAdmission(
                allowed: false,
                reason: "browser_title_unknown",
                contextKnown: false
            )
        }
    }
    if policy.privateBrowsingApps.contains(loweredApp) && context.title.isEmpty {
        return BridgeScreenCaptureAdmission(
            allowed: false,
            reason: "browser_title_unknown",
            contextKnown: false
        )
    }
    return BridgeScreenCaptureAdmission(
        allowed: true,
        reason: "none",
        contextKnown: true
    )
}

private func bridgeScreenCaptureRefusal(
    _ admission: BridgeScreenCaptureAdmission
) -> ([String: Any], Int32) {
    return ([
        "ok": false,
        "error": "screen_capture_refused",
        "capture_admission": admission.receipt,
    ], 2)
}

private func bridgeForegroundContextMatches(
    _ before: BridgeForegroundWindowContext,
    _ after: BridgeForegroundWindowContext
) -> Bool {
    before.processIdentifier == after.processIdentifier
        && before.windowID == after.windowID
        && before.title == after.title
        && before.bounds.equalTo(after.bounds)
}

private final class BridgeCapturedImageBox: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.aura.desktop.capture-result")
    private var image: CGImage?

    func store(_ value: CGImage) {
        queue.sync { image = value }
    }

    func load() -> CGImage? {
        queue.sync { image }
    }
}

private func bridgeCaptureWindowImage(windowID: CGWindowID) -> CGImage? {
    guard #available(macOS 14.0, *) else {
        return nil
    }
    let semaphore = DispatchSemaphore(value: 0)
    let result = BridgeCapturedImageBox()
    Task {
        defer { semaphore.signal() }
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(
                true,
                onScreenWindowsOnly: true
            )
            guard let window = content.windows.first(where: {
                $0.windowID == windowID
            }) else {
                return
            }
            let configuration = SCStreamConfiguration()
            configuration.width = max(1, Int(window.frame.width))
            configuration.height = max(1, Int(window.frame.height))
            configuration.showsCursor = false
            let filter = SCContentFilter(desktopIndependentWindow: window)
            let image = try await SCScreenshotManager.captureImage(
                contentFilter: filter,
                configuration: configuration
            )
            result.store(image)
        } catch {
            return
        }
    }
    guard semaphore.wait(timeout: .now() + 8.0) == .success else {
        return nil
    }
    return result.load()
}

private func bridgeObserveForegroundFrame() -> ([String: Any], Int32) {
    guard let before = bridgeForegroundWindowContext() else {
        return bridgeScreenCaptureRefusal(bridgeScreenCaptureAdmission())
    }
    let admission = bridgeScreenCaptureAdmission(context: before)
    guard admission.allowed else {
        return bridgeScreenCaptureRefusal(admission)
    }
    guard let image = bridgeCaptureWindowImage(windowID: before.windowID) else {
        return (["ok": false, "error": "screen_capture_unavailable"], 2)
    }
    let representation = NSBitmapImageRep(cgImage: image)
    guard let png = representation.representation(using: .png, properties: [:]) else {
        return (["ok": false, "error": "screen_capture_encoding_failed"], 2)
    }

    guard let after = bridgeForegroundWindowContext() else {
        return (["ok": false, "error": "foreground_changed"], 2)
    }
    let finalAdmission = bridgeScreenCaptureAdmission(context: after)
    guard finalAdmission.allowed else {
        return bridgeScreenCaptureRefusal(finalAdmission)
    }
    guard bridgeForegroundContextMatches(before, after) else {
        return (["ok": false, "error": "foreground_changed"], 2)
    }

    let digest = SHA256.hash(data: png).map { String(format: "%02x", $0) }.joined()
    let contextRevision = [
        String(before.processIdentifier),
        String(before.windowID),
        String(Int(before.bounds.origin.x)),
        String(Int(before.bounds.origin.y)),
        String(Int(before.bounds.width)),
        String(Int(before.bounds.height)),
        before.title,
    ].joined(separator: ":")
    return ([
        "ok": true,
        "schema": "aura.perception.foreground_frame.v1",
        "sequence": nextBridgeFrameSequence(),
        "captured_monotonic_ns": DispatchTime.now().uptimeNanoseconds,
        "context_revision": contextRevision,
        "app": before.appName,
        "title": before.title,
        "window_id": before.windowID,
        "bounds": [
            "x": before.bounds.origin.x,
            "y": before.bounds.origin.y,
            "width": before.bounds.width,
            "height": before.bounds.height,
        ],
        "width": image.width,
        "height": image.height,
        "byte_length": png.count,
        "frame_sha256": digest,
        "frame_base64": png.base64EncodedString(),
        "capture_admission": finalAdmission.receipt,
    ], 0)
}

private func bridgeActivateForPermissionPrompt() {
    NSRunningApplication.current.activate(options: [.activateAllWindows])
}

private func bridgeTypeText(_ text: String, interval: TimeInterval) -> Bool {
    for scalar in text.unicodeScalars {
        var unit = UniChar(scalar.value)
        guard let down = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: true),
              let up = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: false) else {
            return false
        }
        down.keyboardSetUnicodeString(stringLength: 1, unicodeString: &unit)
        up.keyboardSetUnicodeString(stringLength: 1, unicodeString: &unit)
        down.post(tap: .cghidEventTap)
        up.post(tap: .cghidEventTap)
        if interval > 0 { Thread.sleep(forTimeInterval: interval) }
    }
    return true
}

private func bridgeMouseButton(_ name: String) -> (CGMouseButton, CGEventType, CGEventType) {
    switch name.lowercased() {
    case "right": return (.right, .rightMouseDown, .rightMouseUp)
    case "middle": return (.center, .otherMouseDown, .otherMouseUp)
    default: return (.left, .leftMouseDown, .leftMouseUp)
    }
}

private func nativeDesktopBridgeResult(payload: [String: Any]) -> ([String: Any], Int32) {
    let command = String(describing: payload["command"] ?? "probe").lowercased()
    let displayID = CGMainDisplayID()
    let width = Int(CGDisplayPixelsWide(displayID))
    let height = Int(CGDisplayPixelsHigh(displayID))

    switch command {
    case "probe":
        var response: [String: Any] = [
            "ok": true,
            "screen_recording": CGPreflightScreenCaptureAccess(),
            "accessibility": AXIsProcessTrusted(),
            "bundle_identifier": Bundle.main.bundleIdentifier ?? "",
            "width": width,
            "height": height,
        ]
        for (key, value) in bridgeAutomationProbe() {
            response[key] = value
        }
        return (response, 0)
    case "request_screen":
        bridgeActivateForPermissionPrompt()
        let granted = CGRequestScreenCaptureAccess()
        return ([
            "ok": granted,
            "screen_recording": granted,
            "bundle_identifier": Bundle.main.bundleIdentifier ?? "",
            "width": width,
            "height": height,
        ], granted ? 0 : 2)
    case "request_accessibility":
        bridgeActivateForPermissionPrompt()
        let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        let granted = AXIsProcessTrustedWithOptions(options)
        return ([
            "ok": granted,
            "accessibility": granted,
            "bundle_identifier": Bundle.main.bundleIdentifier ?? "",
            "width": width,
            "height": height,
        ], granted ? 0 : 2)
    case "size":
        return (["ok": true, "width": width, "height": height], 0)
    case "position":
        let location = CGEvent(source: nil)?.location ?? .zero
        return (["ok": true, "x": location.x, "y": location.y], 0)
    case "activate_application":
        return bridgeActivateApplication(payload)
    case "foreground_capture_admission":
        let admission = bridgeScreenCaptureAdmission()
        return ([
            "ok": true,
            "capture_admission": admission.receipt,
        ], 0)
    case "frontmost_window_context":
        guard let context = bridgeForegroundWindowContext() else {
            return bridgeScreenCaptureRefusal(bridgeScreenCaptureAdmission())
        }
        let admission = bridgeScreenCaptureAdmission(context: context)
        guard admission.allowed else {
            return bridgeScreenCaptureRefusal(admission)
        }
        return ([
            "ok": true,
            "app": context.appName,
            "title": context.title,
            "window_id": context.windowID,
            "owner_pid": context.processIdentifier,
            "capture_admission": admission.receipt,
        ], 0)
    case "observe_foreground_frame":
        return bridgeObserveForegroundFrame()
    case "screenshot":
        let admission = bridgeScreenCaptureAdmission()
        guard admission.allowed else {
            return bridgeScreenCaptureRefusal(admission)
        }
        guard let path = payload["path"] as? String, !path.isEmpty else {
            return (["ok": false, "error": "screen_capture_unavailable"], 2)
        }
        let target = URL(fileURLWithPath: path)
        try? FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let capture = Process()
        capture.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        capture.arguments = ["-x", "-t", "png", path]
        capture.standardOutput = FileHandle.nullDevice
        capture.standardError = FileHandle.nullDevice
        let finalAdmission = bridgeScreenCaptureAdmission()
        guard finalAdmission.allowed else {
            return bridgeScreenCaptureRefusal(finalAdmission)
        }
        do {
            try capture.run()
            capture.waitUntilExit()
        } catch {
            return (["ok": false, "error": "screen_capture_launch_failed"], 2)
        }
        guard capture.terminationStatus == 0, FileManager.default.fileExists(atPath: path) else {
            return (["ok": false, "error": "screen_capture_write_failed"], 2)
        }
        return (["ok": true, "path": path, "width": width, "height": height], 0)
    case "note_action":
        // An action of hers made some other way (a click sent by another tool, a key pressed through System Events):
        // nothing is done here but to show it is hers.
        return (["ok": true], 0)
    case "move":
        if let refusal = bridgeExpectedForegroundRefusal(payload) {
            return (refusal, 2)
        }
        let point = CGPoint(x: bridgeNumber(payload, "x"), y: bridgeNumber(payload, "y"))
        guard let event = CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: point, mouseButton: .left) else {
            return (["ok": false, "error": "mouse_event_unavailable"], 2)
        }
        event.post(tap: .cghidEventTap)
        return (["ok": true, "x": point.x, "y": point.y], 0)
    case "click":
        if let refusal = bridgeExpectedForegroundRefusal(payload) {
            return (refusal, 2)
        }
        let current = CGEvent(source: nil)?.location ?? .zero
        let point = CGPoint(
            x: bridgeNumber(payload, "x", default: current.x),
            y: bridgeNumber(payload, "y", default: current.y)
        )
        let buttonName = String(describing: payload["button"] ?? "left")
        let (button, downType, upType) = bridgeMouseButton(buttonName)
        let clicks = max(1, Int(bridgeNumber(payload, "clicks", default: 1)))
        let interval = max(0, bridgeNumber(payload, "interval"))
        for clickIndex in 1...clicks {
            guard let down = CGEvent(mouseEventSource: nil, mouseType: downType, mouseCursorPosition: point, mouseButton: button),
                  let up = CGEvent(mouseEventSource: nil, mouseType: upType, mouseCursorPosition: point, mouseButton: button) else {
                return (["ok": false, "error": "mouse_event_unavailable"], 2)
            }
            down.setIntegerValueField(.mouseEventClickState, value: Int64(clickIndex))
            up.setIntegerValueField(.mouseEventClickState, value: Int64(clickIndex))
            down.post(tap: .cghidEventTap)
            up.post(tap: .cghidEventTap)
            if interval > 0 { Thread.sleep(forTimeInterval: interval) }
        }
        return (["ok": true, "x": point.x, "y": point.y, "clicks": clicks], 0)
    case "write":
        if let refusal = bridgeExpectedForegroundRefusal(payload) {
            return (refusal, 2)
        }
        let text = String(describing: payload["text"] ?? "")
        let ok = bridgeTypeText(text, interval: max(0, bridgeNumber(payload, "interval")))
        return (["ok": ok, "characters": text.count], ok ? 0 : 2)
    case "press":
        if let refusal = bridgeExpectedForegroundRefusal(payload) {
            return (refusal, 2)
        }
        let key = String(describing: payload["key"] ?? "")
        let presses = max(1, Int(bridgeNumber(payload, "presses", default: 1)))
        let interval = max(0, bridgeNumber(payload, "interval"))
        for _ in 0..<presses {
            guard bridgePostKey(key) else {
                return (["ok": false, "error": "unsupported_key", "key": key], 2)
            }
            if interval > 0 { Thread.sleep(forTimeInterval: interval) }
        }
        return (["ok": true, "key": key, "presses": presses], 0)
    case "hotkey":
        if let refusal = bridgeExpectedForegroundRefusal(payload) {
            return (refusal, 2)
        }
        let keys = (payload["keys"] as? [String]) ?? []
        guard let finalKey = keys.last else {
            return (["ok": false, "error": "hotkey_requires_key"], 2)
        }
        let ok = bridgePostKey(finalKey, flags: bridgeModifierFlags(Array(keys.dropLast())))
        return (["ok": ok, "keys": keys], ok ? 0 : 2)
    case "scroll":
        if let refusal = bridgeExpectedForegroundRefusal(payload) {
            return (refusal, 2)
        }
        let amount = Int32(bridgeNumber(payload, "amount"))
        guard let event = CGEvent(
            scrollWheelEvent2Source: nil,
            units: .line,
            wheelCount: 1,
            wheel1: amount,
            wheel2: 0,
            wheel3: 0
        ) else {
            return (["ok": false, "error": "scroll_event_unavailable"], 2)
        }
        event.post(tap: .cghidEventTap)
        return (["ok": true, "amount": amount], 0)
    default:
        return (["ok": false, "error": "unsupported_command", "command": command], 2)
    }
}

private func nativeDesktopBridgeCommandRequiresMainThread(payload: [String: Any]) -> Bool {
    let command = String(describing: payload["command"] ?? "probe").lowercased()
    return command == "request_screen" || command == "request_accessibility"
}

private func evaluateNativeDesktopBridge(payload: [String: Any]) -> ([String: Any], Int32) {
    if Thread.isMainThread || !nativeDesktopBridgeCommandRequiresMainThread(payload: payload) {
        return nativeDesktopBridgeResult(payload: payload)
    }
    var bridgedResult: ([String: Any], Int32) = (["ok": false, "error": "main_thread_bridge_uninitialized"], 2)
    DispatchQueue.main.sync {
        bridgedResult = nativeDesktopBridgeResult(payload: payload)
    }
    return bridgedResult
}

private func runNativeDesktopBridge(payload: [String: Any]) -> Never {
    let (result, status) = evaluateNativeDesktopBridge(payload: payload)
    bridgeJSON(result, status: status)
}

private let pollInterval: TimeInterval = 0.8
// The server waits up to 2.5 seconds before returning a bounded boot snapshot.
private let bootPollTimeout: TimeInterval = 3.5
private let bootMarkerTTL: TimeInterval = 180.0
private let unhealthyBootWindow: TimeInterval = 90.0
private let stalledRecoveryWindow: TimeInterval = 300.0

private struct BootSnapshot {
    let statusCode: Int
    let payload: [String: Any]

    var canAuthorizeReplacement: Bool {
        guard payload["boot_phase"] is String else { return false }
        // A cache or manifest fallback describes an earlier observation.
        let cache = payload["cache_status"] as? String
        return cache == nil || cache == "fresh"
    }

    var bootPhase: String {
        String(describing: payload["boot_phase"] ?? "kernel_bootstrap")
    }

    var statusMessage: String {
        if let text = payload["status_message"] as? String, !text.isEmpty {
            return text
        }
        return "Aura is booting…"
    }

    var progress: Double {
        if let value = payload["progress"] as? NSNumber {
            return value.doubleValue
        }
        if let value = payload["progress"] as? Double {
            return value
        }
        if let value = payload["progress"] as? Int {
            return Double(value)
        }
        return 8.0
    }

    var conversationReady: Bool {
        (payload["conversation_ready"] as? Bool) == true
    }

    var systemReady: Bool {
        (payload["system_ready"] as? Bool) == true
    }

    var status: String {
        String(describing: payload["status"] ?? "booting")
    }

    var semver: String {
        String(describing: payload["semver"] ?? "")
    }

    var runtimeAge: TimeInterval {
        if let value = payload["runtime_age_s"] as? NSNumber {
            return value.doubleValue
        }
        if let value = payload["runtime_age_s"] as? Double {
            return value
        }
        if let orchestrator = payload["orchestrator"] as? [String: Any] {
            if let value = orchestrator["uptime"] as? NSNumber {
                return value.doubleValue
            }
            if let value = orchestrator["uptime"] as? Double {
                return value
            }
        }
        return 0.0
    }

    var runtimeIntegrityOK: Bool {
        return (checks["runtime_integrity"] as? Bool) ?? true
    }

    var checks: [String: Any] {
        (payload["checks"] as? [String: Any]) ?? [:]
    }

    var runtimeLoopRunning: Bool {
        (checks["running"] as? Bool) ?? true
    }

    var startupInProgress: Bool {
        // `running` is the orchestrator's post-initialization state, not the
        // liveness of the process serving this health response.
        (checks["orchestrator_present"] as? Bool) == true
            && (checks["startup_latched"] as? Bool) == false
            && !runtimeLoopRunning
    }

    var runtimeContractHealthy: Bool {
        (checks["runtime_contract_healthy"] as? Bool) ?? true
    }

    var lastFailureReason: String {
        if let lane = payload["conversation_lane"] as? [String: Any],
           let reason = lane["last_failure_reason"] as? String {
            return reason
        }
        return ""
    }

    var launcherReady: Bool {
        if let value = payload["launcher_ready"] as? Bool {
            return value
        }
        let normalized = bootPhase.lowercased()
        if (payload["ready"] as? Bool) == true {
            return true
        }
        return normalized == "kernel_ready" || normalized == "proxy_ready"
    }

    var conversationOperational: Bool {
        if conversationReady {
            return true
        }
        if let lane = payload["conversation_lane"] as? [String: Any] {
            let state = String(describing: lane["state"] ?? "").lowercased()
            if [
                "ready",
                "serving",
                "working",
                "generating",
                "busy",
                "foreground_generation",
                "handshaking",
            ].contains(state) {
                return true
            }
            if (lane["warmup_in_flight"] as? Bool) == true {
                return true
            }
        }
        let normalized = bootPhase.lowercased()
        return [
            "conversation_operational",
            "conversation_working",
            "kernel_ready",
            "proxy_ready",
        ].contains(normalized)
    }

    var runtimeHasUserVisibleHandoff: Bool {
        launcherReady || systemReady || conversationOperational
    }

    var blockers: [String] {
        (payload["blockers"] as? [String]) ?? []
    }

    var phaseDisplay: String {
        bootPhase.replacingOccurrences(of: "_", with: " ")
    }

    var hasDeadMindTickBlocker: Bool {
        blockers.contains { blocker in
            blocker == "important:mind_tick" || blocker == "contract/important:mind_tick"
        }
    }

    var hasEventLoopMonitorBlocker: Bool {
        blockers.contains { blocker in
            blocker == "important:event_loop_monitor" || blocker == "contract/important:event_loop_monitor"
        }
    }

    var staleRuntimeFailureReason: String? {
        if !canAuthorizeReplacement || startupInProgress || runtimeHasUserVisibleHandoff {
            return nil
        }
        let normalized = bootPhase.lowercased()
        if runtimeAge >= 45.0 && !runtimeLoopRunning {
            return "Existing runtime lock points at a process whose boot loop is no longer running."
        }
        // A dead mind tick only warrants replacement when the runtime is NOT
        // actually serving the user (a true zombie: foreground looks open but
        // cognition is gone). If the conversation lane / system is live
        // (runtimeHasUserVisibleHandoff), a transient background-loop stall — e.g.
        // the periodic dream-consolidation freeze, or a memory-backpressured tick —
        // must surface in telemetry, NOT SIGTERM a runtime the user can still talk
        // to and trigger a respawn during the slow 32B warm. Kernel death itself is
        // caught by the REQUIRED kernel probe. (2026-07: this line replaced healthy
        // runtimes on a transient false-death → serial respawn.)
        if runtimeAge >= 90.0 && hasDeadMindTickBlocker && !runtimeHasUserVisibleHandoff {
            return "Existing runtime has a dead mind tick and no live conversation lane; replacing the zombie session."
        }

        // After Aura is openable or the conversation lane is doing real work,
        // the launcher is an observer. Core-loop degradation must surface in
        // health/neural telemetry, not SIGTERM the user's active session. The
        // explicit Force Stop button remains the operator-owned escape hatch.
        // A dead mind tick is the exception: it means the foreground can look
        // open while the canonical cognition loop is already gone.
        if runtimeHasUserVisibleHandoff {
            return nil
        }
        if runtimeAge >= 90.0 && (hasDeadMindTickBlocker || hasEventLoopMonitorBlocker) {
            return "Existing runtime is explicitly blocked by a dead core loop."
        }
        if runtimeAge >= 90.0 && normalized == "kernel_warming" && !runtimeContractHealthy {
            return "Existing runtime stayed in kernel warming with an unhealthy runtime contract."
        }
        return nil
    }

    func replacementReason(expectedSemver: String) -> String? {
        guard canAuthorizeReplacement else { return nil }
        let trimmedExpected = expectedSemver.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedExpected = trimmedExpected.split(separator: "-", maxSplits: 1).first.map(String.init) ?? trimmedExpected
        let normalizedServed = semver.trimmingCharacters(in: .whitespacesAndNewlines).split(separator: "-", maxSplits: 1).first.map(String.init) ?? semver
        if !normalizedExpected.isEmpty, !normalizedServed.isEmpty, normalizedServed != normalizedExpected {
            return "Existing runtime is serving build \(semver), but launcher expects \(trimmedExpected)."
        }

        if let staleReason = staleRuntimeFailureReason {
            return staleReason
        }

        // Initialization can publish unavailable probes while it materializes
        // their owners. Elapsed time cannot turn those into a dead runtime.
        if startupInProgress {
            return nil
        }

        // Once the kernel has completed handoff, the launcher is an observer.
        // A foreground conversation can transiently return 5xx while Cortex
        // resets or a quality gate retries; converting that into --reboot
        // destroys the user's session and the model's warm state. Runtime
        // recovery owns post-handoff failures. Forced replacement remains
        // available through the explicit UI action.
        if runtimeHasUserVisibleHandoff {
            return nil
        }

        let normalized = bootPhase.lowercased()
        if !runtimeIntegrityOK && runtimeAge >= 60.0 {
            return "Existing runtime lost integrity markers and should be refreshed."
        }
        if statusCode >= 500 && runtimeAge >= unhealthyBootWindow {
            return "Existing runtime has been unhealthy for too long."
        }
        if normalized == "conversation_recovering" && !conversationReady && runtimeAge >= stalledRecoveryWindow {
            return "Conversation lane has been recovering for too long."
        }
        if normalized == "kernel_warming" && runtimeAge >= stalledRecoveryWindow {
            return "Kernel boot has been warming too long without becoming healthy."
        }
        return nil
    }
}

private enum LaunchAttemptResult {
    case launched
    case observingExistingBoot
    case failed(String)
}

private extension NSColor {
    static let auraCanvasTop = NSColor(calibratedRed: 0.08, green: 0.09, blue: 0.15, alpha: 1.0)
    static let auraCanvasBottom = NSColor(calibratedRed: 0.03, green: 0.04, blue: 0.08, alpha: 1.0)
    static let auraPanel = NSColor(calibratedRed: 0.10, green: 0.11, blue: 0.18, alpha: 0.90)
    static let auraPanelBorder = NSColor(calibratedRed: 0.40, green: 0.32, blue: 0.80, alpha: 0.34)
    static let auraTrack = NSColor(calibratedRed: 0.16, green: 0.18, blue: 0.25, alpha: 1.0)
    static let auraCyan = NSColor(calibratedRed: 0.18, green: 0.86, blue: 1.0, alpha: 1.0)
    static let auraBlue = NSColor(calibratedRed: 0.18, green: 0.49, blue: 1.0, alpha: 1.0)
    static let auraViolet = NSColor(calibratedRed: 0.61, green: 0.36, blue: 1.0, alpha: 1.0)
    static let auraAmber = NSColor(calibratedRed: 1.0, green: 0.73, blue: 0.30, alpha: 1.0)
    static let auraTextMuted = NSColor(calibratedWhite: 0.74, alpha: 1.0)
    // The web splash and the app (interface/static/aura.css, design_tokens.css): near-black, warm white and lavender.
    static let auraNight = NSColor(srgbRed: 0.020, green: 0.012, blue: 0.035, alpha: 1.0)
    static let auraInk = NSColor(srgbRed: 0.957, green: 0.929, blue: 0.894, alpha: 1.0)
    static let auraLavender = NSColor(srgbRed: 0.694, green: 0.643, blue: 1.0, alpha: 1.0)
    static let auraTeal = NSColor(srgbRed: 0.384, green: 0.784, blue: 0.902, alpha: 1.0)

    /// This colour mixed with ``other``, by how far along it is from 0 to 1.
    func mixed(with other: NSColor, by share: CGFloat) -> NSColor {
        blended(withFraction: max(0, min(1, share)), of: other) ?? self
    }
}

/// Whether the person has asked their Mac for less motion. What moves here stays still for them.
private var motionIsReduced: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }

/// The window's ground: near-black, as on the web splash, where "the wordmark and the neuron should be the only light
/// sources in the frame". It is drawn here and is never glass. It was an NSVisualEffectView blending with what was
/// behind the window, so whatever the person had open showed through as a smear of its colour.
private final class LauncherBackgroundView: NSView {
    private let hazeLayer = CAGradientLayer()
    private let scanlineLayer = CAShapeLayer()
    private let grainLayer = CALayer()

    /// Where her mark is, so that the ground is lit from there.
    var lightCentre = CGPoint(x: 0.21, y: 0.62) {
        didSet { needsLayout = true }
    }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer = CALayer()
        layer?.masksToBounds = true
        layer?.cornerRadius = 20
        layer?.cornerCurve = .continuous
        layer?.backgroundColor = NSColor.auraNight.cgColor

        hazeLayer.type = .radial
        hazeLayer.colors = [
            NSColor(srgbRed: 0.420, green: 0.270, blue: 0.950, alpha: 0.17).cgColor,
            NSColor(srgbRed: 0.330, green: 0.230, blue: 0.850, alpha: 0.06).cgColor,
            NSColor(srgbRed: 0.330, green: 0.230, blue: 0.850, alpha: 0.0).cgColor,
        ]
        hazeLayer.locations = [0.0, 0.42, 1.0]
        layer?.addSublayer(hazeLayer)

        scanlineLayer.fillColor = nil
        scanlineLayer.strokeColor = NSColor.white.withAlphaComponent(0.016).cgColor
        scanlineLayer.lineWidth = 1
        layer?.addSublayer(scanlineLayer)

        // A light this faint on near-black falls in steps that can be seen. Grain breaks them up, and the splash's
        // wordmark has it too.
        if let grain = Self.grain(side: 128) {
            grainLayer.backgroundColor = NSColor(patternImage: grain).cgColor
            grainLayer.opacity = 0.035
            layer?.addSublayer(grainLayer)
        }
    }

    /// A tile of grey noise, the same each time.
    private static func grain(side: Int) -> NSImage? {
        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: side, pixelsHigh: side, bitsPerSample: 8, samplesPerPixel: 1,
            hasAlpha: false, isPlanar: false, colorSpaceName: .deviceWhite, bytesPerRow: side, bitsPerPixel: 8
        ), let pixels = rep.bitmapData else { return nil }
        var state: UInt32 = 0x9E37_79B9
        for place in 0..<(side * side) {
            state ^= state << 13
            state ^= state >> 17
            state ^= state << 5
            pixels[place] = UInt8(truncatingIfNeeded: state >> 24)
        }
        let image = NSImage(size: NSSize(width: side / 2, height: side / 2))
        image.addRepresentation(rep)
        return image
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        // A round light, whatever the shape of the window.
        let reach = bounds.width * 0.52
        let centre = CGPoint(x: bounds.width * lightCentre.x, y: bounds.height * lightCentre.y)
        hazeLayer.frame = CGRect(x: centre.x - reach, y: centre.y - reach, width: reach * 2, height: reach * 2)
        hazeLayer.startPoint = CGPoint(x: 0.5, y: 0.5)
        hazeLayer.endPoint = CGPoint(x: 1.0, y: 1.0)

        grainLayer.frame = bounds
        scanlineLayer.frame = bounds
        let lines = CGMutablePath()
        var y: CGFloat = 0.5
        while y < bounds.height {
            lines.move(to: CGPoint(x: 0, y: y))
            lines.addLine(to: CGPoint(x: bounds.width, y: y))
            y += 4
        }
        scanlineLayer.path = lines
    }
}

/// The light around her mark: round, centred on it, and gone by its edge. It was a flat disc with an edge of its own,
/// six points off her mark's centre, that grew from its corner as it pulsed.
private final class SigilLightView: NSView {
    private let light = CAGradientLayer()

    init() {
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false
        wantsLayer = true
        light.type = .radial
        light.colors = [
            NSColor(srgbRed: 0.62, green: 0.32, blue: 1.0, alpha: 0.34).cgColor,
            NSColor(srgbRed: 0.30, green: 0.42, blue: 0.95, alpha: 0.12).cgColor,
            NSColor(srgbRed: 0.30, green: 0.42, blue: 0.95, alpha: 0.0).cgColor,
        ]
        light.locations = [0.0, 0.46, 1.0]
        light.startPoint = CGPoint(x: 0.5, y: 0.5)
        light.endPoint = CGPoint(x: 1.0, y: 1.0)
        layer?.addSublayer(light)
        guard !motionIsReduced else { return }
        let breathe = CABasicAnimation(keyPath: "opacity")
        breathe.fromValue = 0.62
        breathe.toValue = 1.0
        breathe.duration = 3.2
        breathe.autoreverses = true
        breathe.repeatCount = .infinity
        breathe.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        light.add(breathe, forKey: "breathe")
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func layout() {
        super.layout()
        light.frame = bounds
    }
}

/// How far her start has come, as a row of cells: the square pixels her mark's signals are drawn in, filling from the
/// cyan of its dendrites to the violet of its axon. The cell being filled is lit by how much of it is done.
private final class PixelMeterView: NSView {
    private static let cell = CGSize(width: 8, height: 10)
    private static let gap: CGFloat = 4
    private var cells: [CALayer] = []
    private let head = CALayer()

    var progress: Double = 0 {
        didSet {
            setAccessibilityValue(Int(progress.rounded()))
            needsLayout = true
        }
    }

    /// Her start has stopped: what was done is dimmed, and nothing is being filled.
    var isStopped = false {
        didSet { needsLayout = true }
    }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer = CALayer()
        layer?.masksToBounds = false
        setAccessibilityElement(true)
        setAccessibilityRole(.progressIndicator)
        setAccessibilityLabel("How far Aura has started")
        setAccessibilityMinValue(0)
        setAccessibilityMaxValue(100)

        head.shadowColor = NSColor.auraLavender.cgColor
        head.shadowOpacity = 0.9
        head.shadowRadius = 7
        head.shadowOffset = .zero
        guard !motionIsReduced else { return }
        // It blinks in steps, as her mark's cell body fires.
        let blink = CAKeyframeAnimation(keyPath: "opacity")
        blink.values = [1.0, 0.35]
        blink.keyTimes = [0, 0.5, 1.0]
        blink.calculationMode = .discrete
        blink.duration = 1.1
        blink.repeatCount = .infinity
        head.add(blink, forKey: "blink")
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }

        let size = Self.cell
        let count = max(1, Int((bounds.width + Self.gap) / (size.width + Self.gap)))
        // Whatever is left over goes into the gaps, so the row begins and ends where the text does.
        let pitch = count > 1 ? (bounds.width - size.width) / CGFloat(count - 1) : 0
        while cells.count < count {
            let one = CALayer()
            one.cornerRadius = 1.5
            layer?.addSublayer(one)
            cells.append(one)
        }
        while cells.count > count {
            cells.removeLast().removeFromSuperlayer()
        }
        if head.superlayer == nil {
            head.cornerRadius = 1.5
            layer?.addSublayer(head)
        }

        let filled = max(0.0, min(100.0, progress)) / 100.0 * Double(count)
        let whole = min(count, Int(filled))
        let y = ((bounds.height - size.height) / 2).rounded()
        for (place, one) in cells.enumerated() {
            one.frame = CGRect(x: CGFloat(place) * pitch, y: y, width: size.width, height: size.height)
            let along = count > 1 ? CGFloat(place) / CGFloat(count - 1) : 0
            let lit = NSColor.auraTeal.mixed(with: .auraLavender, by: along)
            one.backgroundColor = (place < whole ? lit.withAlphaComponent(isStopped ? 0.34 : 1.0)
                : NSColor.white.withAlphaComponent(0.075)).cgColor
        }
        let isDone = whole >= count || isStopped
        head.isHidden = isDone
        if !isDone {
            let along = count > 1 ? CGFloat(whole) / CGFloat(count - 1) : 0
            let done = CGFloat(filled - Double(whole))
            head.frame = cells[whole].frame
            head.backgroundColor = NSColor.auraTeal.mixed(with: .auraLavender, by: along)
                .mixed(with: .white, by: 0.45).withAlphaComponent(0.45 + 0.55 * done).cgColor
        }
    }
}

/// What her start is doing now: a lit pixel and its name. The name was a text field stretched to a pill's height, and
/// AppKit draws a field's text at its top, so it never sat in the middle.
private final class PhaseLineView: NSView {
    private let light = CALayer()
    private let label = NSTextField(labelWithString: "")

    var text: String = "" {
        didSet {
            label.attributedStringValue = NSAttributedString(string: text.uppercased(), attributes: [
                .font: NSFont.monospacedSystemFont(ofSize: 11, weight: .semibold), .kern: 1.6, .foregroundColor: colour,
            ])
        }
    }

    var colour: NSColor = .auraLavender {
        didSet {
            light.backgroundColor = colour.cgColor
            light.shadowColor = colour.cgColor
            let held = text
            text = held
        }
    }

    init(_ text: String) {
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false
        wantsLayer = true
        light.cornerRadius = 1
        light.shadowOpacity = 0.95
        light.shadowRadius = 5
        light.shadowOffset = .zero
        layer?.addSublayer(light)
        label.translatesAutoresizingMaskIntoConstraints = false
        label.lineBreakMode = .byTruncatingTail
        label.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        addSubview(label)
        NSLayoutConstraint.activate([
            label.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 18),
            label.trailingAnchor.constraint(equalTo: trailingAnchor),
            label.centerYAnchor.constraint(equalTo: centerYAnchor),
            heightAnchor.constraint(equalToConstant: 16),
        ])
        self.text = text
        let held = colour
        colour = held
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func layout() {
        super.layout()
        light.frame = CGRect(x: 2, y: (bounds.height - 7) / 2, width: 7, height: 7)
    }
}

/// Scanline-cut wordmark, matching the web splash's treatment: the glyphs are
/// filled with horizontal stripes and bloomed with a layered neon glow.
///
/// The striped glyphs are composited offscreen first, then drawn into the view
/// through `setShadow`. Drawing stripes directly under a text clip would confine
/// the shadow to the clip region and kill the bloom — the glow has to come from
/// an already-striped image.
private final class ScanlineWordmarkView: NSView {
    var text: String { didSet { invalidateCache() } }
    var tint: NSColor { didSet { invalidateCache() } }
    var glow: NSColor { didSet { invalidateCache() } }
    var pointSize: CGFloat { didSet { invalidateCache() } }

    /// Stripe pitch as a fraction of point size, so it tracks the type like the
    /// web build's `em`-based pitch.
    private let stripeRatio: CGFloat = 0.055
    private var cachedImage: NSImage?
    private var cachedScale: CGFloat = 0

    init(text: String, tint: NSColor, glow: NSColor, pointSize: CGFloat) {
        self.text = text
        self.tint = tint
        self.glow = glow
        self.pointSize = pointSize
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false
        wantsLayer = true
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    private func invalidateCache() {
        cachedImage = nil
        invalidateIntrinsicContentSize()
        needsDisplay = true
    }

    private var font: NSFont {
        // Avenir Next Heavy reads closest to the web build's Syne 900; the
        // system black weight is a dependable fallback on any macOS.
        NSFont(name: "AvenirNextCondensed-Heavy", size: pointSize)
            ?? NSFont.systemFont(ofSize: pointSize, weight: .black)
    }

    private var attributes: [NSAttributedString.Key: Any] {
        [
            .font: font,
            .kern: pointSize * 0.02,
            .foregroundColor: NSColor.white,
        ]
    }

    override var intrinsicContentSize: NSSize {
        let size = (text as NSString).size(withAttributes: attributes)
        // Room for the bloom so it is never clipped by the view bounds.
        return NSSize(width: ceil(size.width) + pointSize * 0.5,
                      height: ceil(size.height) + pointSize * 0.35)
    }

    /// White glyphs -> stripe clip -> tinted stripes, as a standalone image.
    private func stripedImage(scale: CGFloat) -> NSImage? {
        let size = intrinsicContentSize
        guard size.width > 1, size.height > 1 else { return nil }
        let pixelsWide = Int(size.width * scale)
        let pixelsHigh = Int(size.height * scale)
        guard pixelsWide > 0, pixelsHigh > 0,
              let rep = NSBitmapImageRep(
                bitmapDataPlanes: nil,
                pixelsWide: pixelsWide,
                pixelsHigh: pixelsHigh,
                bitsPerSample: 8,
                samplesPerPixel: 4,
                hasAlpha: true,
                isPlanar: false,
                colorSpaceName: .deviceRGB,
                bytesPerRow: 0,
                bitsPerPixel: 0
              )
        else { return nil }
        rep.size = size

        NSGraphicsContext.saveGraphicsState()
        defer { NSGraphicsContext.restoreGraphicsState() }
        guard let gctx = NSGraphicsContext(bitmapImageRep: rep) else { return nil }
        NSGraphicsContext.current = gctx
        let ctx = gctx.cgContext

        let attributed = NSAttributedString(string: text, attributes: attributes)
        let textSize = attributed.size()
        let origin = NSPoint(x: (size.width - textSize.width) / 2.0,
                             y: (size.height - textSize.height) / 2.0)
        attributed.draw(at: origin)

        // Punch transparent bands through the glyphs. destinationOut keeps the
        // stripe geometry independent of glyph shape, exactly like the CSS
        // repeating-gradient clipped to text.
        ctx.saveGState()
        ctx.setBlendMode(.destinationOut)
        let stripe = max(1.0, pointSize * stripeRatio)
        let period = stripe * 1.92
        ctx.setFillColor(NSColor.black.cgColor)
        var y = origin.y
        while y < size.height {
            ctx.fill(CGRect(x: 0, y: y + stripe, width: size.width, height: period - stripe))
            y += period
        }
        ctx.restoreGState()

        // Tint the surviving stripes.
        ctx.saveGState()
        ctx.setBlendMode(.sourceIn)
        ctx.setFillColor(tint.cgColor)
        ctx.fill(CGRect(origin: .zero, size: size))
        ctx.restoreGState()

        let image = NSImage(size: size)
        image.addRepresentation(rep)
        return image
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        let scale = window?.backingScaleFactor ?? 2.0
        if cachedImage == nil || cachedScale != scale {
            cachedImage = stripedImage(scale: scale)
            cachedScale = scale
        }
        guard let image = cachedImage else { return }
        let rect = NSRect(origin: .zero, size: image.size)

        // Layered bloom, mirroring the web build's drop-shadow chain.
        for (blur, alpha) in [(3.0, 0.90), (14.0, 0.50), (40.0, 0.24)] {
            ctx.saveGState()
            ctx.setShadow(offset: .zero,
                          blur: CGFloat(blur),
                          color: glow.withAlphaComponent(CGFloat(alpha)).cgColor)
            image.draw(in: rect)
            ctx.restoreGState()
        }
        image.draw(in: rect)
    }
}

/// Aura's neuron mark — a retro-arcade cell.
///
/// Chunky low-poly soma, dendrites that branch out to square terminal nodes,
/// and a myelinated axon. Signal "spikes" are drawn as PIXELS (square, no
/// corner radius) and are driven along the real dendrite/axon paths by
/// CAKeyframeAnimations bound to those exact paths, so a spike is always on
/// its fibre rather than approximated with offsets. A scanline overlay and a
/// stepped soma pulse give it the CRT/arcade feel.
private final class AuraSigilView: NSView {
    private let cage = CALayer()

    init(diameter: CGFloat) {
        super.init(frame: NSRect(x: 0, y: 0, width: diameter, height: diameter))
        translatesAutoresizingMaskIntoConstraints = false
        wantsLayer = true
        build(diameter: diameter)
        NSLayoutConstraint.activate([
            widthAnchor.constraint(equalToConstant: diameter),
            heightAnchor.constraint(equalToConstant: diameter),
        ])
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    /// A square "pixel" node — the arcade vocabulary. Round dots read as an
    /// atom; squares read as a sprite.
    private func pixel(size: CGFloat, color: NSColor, at point: CGPoint) -> CALayer {
        let node = CALayer()
        node.bounds = CGRect(x: 0, y: 0, width: size, height: size)
        node.position = point
        node.backgroundColor = color.cgColor
        node.shadowColor = color.cgColor
        node.shadowOpacity = 0.95
        node.shadowRadius = size * 1.1
        node.shadowOffset = .zero
        return node
    }

    private func build(diameter: CGFloat) {
        guard let root = layer else { return }
        let center = CGPoint(x: diameter / 2, y: diameter / 2)
        let somaR = diameter * 0.135

        cage.frame = CGRect(x: 0, y: 0, width: diameter, height: diameter)
        root.addSublayer(cage)

        // ── Dendrites: branching fibres reaching up/out from the soma ──────
        // (angle, length, whether it forks)
        let dendrites: [(angle: CGFloat, reach: CGFloat, fork: Bool)] = [
            (128, 0.40, true),
            (168, 0.34, false),
            (96,  0.36, true),
            (212, 0.32, true),
            (58,  0.30, false),
        ]

        var spikePaths: [(path: CGPath, period: Double, color: NSColor)] = []

        for dendrite in dendrites {
            let radians = dendrite.angle * .pi / 180
            let reach = diameter * dendrite.reach
            // Step out from the soma edge in two segments so the fibre has a
            // hand-drawn kink rather than a straight ray.
            let root0 = CGPoint(x: center.x + cos(radians) * somaR,
                                y: center.y + sin(radians) * somaR)
            let mid = CGPoint(x: center.x + cos(radians - 0.16) * reach * 0.58,
                              y: center.y + sin(radians - 0.16) * reach * 0.58)
            let tip = CGPoint(x: center.x + cos(radians + 0.08) * reach,
                              y: center.y + sin(radians + 0.08) * reach)

            let fibre = CGMutablePath()
            fibre.move(to: root0)
            fibre.addLine(to: mid)
            fibre.addLine(to: tip)

            let branch = CAShapeLayer()
            branch.frame = cage.bounds
            branch.path = fibre
            branch.fillColor = nil
            branch.strokeColor = NSColor.auraCyan.withAlphaComponent(0.62).cgColor
            branch.lineWidth = 1.8
            branch.lineJoin = .miter
            branch.lineCap = .square
            branch.shadowColor = NSColor.auraCyan.cgColor
            branch.shadowOpacity = 0.7
            branch.shadowRadius = 4
            branch.shadowOffset = .zero
            cage.addSublayer(branch)

            cage.addSublayer(pixel(size: diameter * 0.030, color: .auraCyan, at: tip))

            if dendrite.fork {
                let forkTip = CGPoint(x: center.x + cos(radians + 0.34) * reach * 0.88,
                                      y: center.y + sin(radians + 0.34) * reach * 0.88)
                let twig = CGMutablePath()
                twig.move(to: mid)
                twig.addLine(to: forkTip)
                let twigLayer = CAShapeLayer()
                twigLayer.frame = cage.bounds
                twigLayer.path = twig
                twigLayer.fillColor = nil
                twigLayer.strokeColor = NSColor.auraCyan.withAlphaComponent(0.42).cgColor
                twigLayer.lineWidth = 1.3
                twigLayer.lineCap = .square
                cage.addSublayer(twigLayer)
                cage.addSublayer(pixel(size: diameter * 0.022, color: .auraCyan, at: forkTip))
            }

            // Spikes travel INWARD (tip -> soma), the direction a dendrite
            // actually carries signal.
            let inbound = CGMutablePath()
            inbound.move(to: tip)
            inbound.addLine(to: mid)
            inbound.addLine(to: root0)
            spikePaths.append((inbound, 2.2 + Double(dendrite.reach) * 2.4, .auraCyan))
        }

        // ── Axon: down-right, myelin-segmented, with terminal boutons ──────
        let axonStart = CGPoint(x: center.x + somaR * 0.72, y: center.y - somaR * 0.72)
        let axonKnee = CGPoint(x: center.x + diameter * 0.20, y: center.y - diameter * 0.26)
        let axonEnd = CGPoint(x: center.x + diameter * 0.40, y: center.y - diameter * 0.33)

        let axon = CGMutablePath()
        axon.move(to: axonStart)
        axon.addLine(to: axonKnee)
        axon.addLine(to: axonEnd)

        let axonLayer = CAShapeLayer()
        axonLayer.frame = cage.bounds
        axonLayer.path = axon
        axonLayer.fillColor = nil
        axonLayer.strokeColor = NSColor.auraViolet.withAlphaComponent(0.85).cgColor
        axonLayer.lineWidth = 2.6
        axonLayer.lineCap = .butt
        axonLayer.lineJoin = .miter
        // Myelin sheath, drawn as chunky dashes — reads as segmented armour.
        axonLayer.lineDashPattern = [6, 3]
        axonLayer.shadowColor = NSColor.auraViolet.cgColor
        axonLayer.shadowOpacity = 0.8
        axonLayer.shadowRadius = 5
        axonLayer.shadowOffset = .zero
        cage.addSublayer(axonLayer)

        // Terminal boutons: three square pads at the axon end.
        for offset in [CGPoint(x: 0, y: 0),
                       CGPoint(x: diameter * 0.045, y: diameter * 0.050),
                       CGPoint(x: diameter * 0.052, y: -diameter * 0.042)] {
            let pad = CGPoint(x: axonEnd.x + offset.x, y: axonEnd.y + offset.y)
            let stub = CGMutablePath()
            stub.move(to: axonEnd)
            stub.addLine(to: pad)
            let stubLayer = CAShapeLayer()
            stubLayer.frame = cage.bounds
            stubLayer.path = stub
            stubLayer.fillColor = nil
            stubLayer.strokeColor = NSColor.auraViolet.withAlphaComponent(0.6).cgColor
            stubLayer.lineWidth = 1.4
            stubLayer.lineCap = .square
            cage.addSublayer(stubLayer)
            cage.addSublayer(pixel(size: diameter * 0.028, color: .auraViolet, at: pad))
        }

        spikePaths.append((axon, 1.7, .auraViolet))

        // ── Travelling spikes ─────────────────────────────────────────────
        // A spike that cannot travel is no spike: there are none where motion is reduced.
        for (index, spike) in spikePaths.enumerated() where !motionIsReduced {
            let dot = pixel(size: diameter * 0.034, color: .white, at: center)
            dot.shadowColor = spike.color.cgColor
            dot.shadowRadius = diameter * 0.05
            cage.addSublayer(dot)

            let travel = CAKeyframeAnimation(keyPath: "position")
            travel.path = spike.path
            travel.duration = spike.period
            travel.repeatCount = .infinity
            // Stepped, not paced: a spike should tick along its fibre like a
            // sprite on a grid rather than glide.
            travel.calculationMode = .discrete
            travel.timeOffset = spike.period * (0.13 * Double(index + 1))
            travel.isRemovedOnCompletion = false
            dot.add(travel, forKey: "spike")
        }

        // ── Soma: chunky hexagon, not a sphere ────────────────────────────
        let soma = CGMutablePath()
        for corner in 0..<6 {
            let a = (CGFloat(corner) * 60 - 90) * .pi / 180
            let point = CGPoint(x: center.x + cos(a) * somaR, y: center.y + sin(a) * somaR)
            if corner == 0 { soma.move(to: point) } else { soma.addLine(to: point) }
        }
        soma.closeSubpath()

        let somaLayer = CAShapeLayer()
        somaLayer.frame = cage.bounds
        somaLayer.path = soma
        somaLayer.fillColor = NSColor.auraViolet.cgColor
        somaLayer.strokeColor = NSColor.auraCyan.withAlphaComponent(0.9).cgColor
        somaLayer.lineWidth = 2.0
        somaLayer.lineJoin = .miter
        somaLayer.shadowColor = NSColor.auraCyan.cgColor
        somaLayer.shadowOpacity = 0.9
        somaLayer.shadowRadius = 13
        somaLayer.shadowOffset = .zero
        root.addSublayer(somaLayer)

        // Nucleus pixel.
        root.addSublayer(pixel(size: somaR * 0.52, color: NSColor.white.withAlphaComponent(0.92),
                               at: CGPoint(x: center.x, y: center.y + somaR * 0.06)))

        // Stepped "firing" pulse — discrete frames, like an arcade sprite
        // cycling, rather than a smooth breath.
        let fire = CAKeyframeAnimation(keyPath: "opacity")
        fire.values = [0.62, 1.0, 0.78, 1.0, 0.66]
        fire.keyTimes = [0, 0.18, 0.42, 0.63, 1.0]
        fire.calculationMode = .discrete
        fire.duration = 1.9
        fire.repeatCount = .infinity
        if !motionIsReduced {
            somaLayer.add(fire, forKey: "fire")
        }

        // ── CRT scanlines over the whole mark ─────────────────────────────
        let scan = CAShapeLayer()
        scan.frame = cage.bounds
        let lines = CGMutablePath()
        var y: CGFloat = 0
        while y < diameter {
            lines.move(to: CGPoint(x: 0, y: y))
            lines.addLine(to: CGPoint(x: diameter, y: y))
            y += 3
        }
        scan.path = lines
        scan.strokeColor = NSColor.black.withAlphaComponent(0.22).cgColor
        scan.lineWidth = 1
        // With no plate behind her mark, the square they fill could be seen. They fade before its edge.
        let fade = CAGradientLayer()
        fade.frame = cage.bounds
        fade.type = .radial
        fade.colors = [NSColor.black.cgColor, NSColor.black.cgColor, NSColor.clear.cgColor]
        fade.locations = [0.0, 0.34, 0.86]
        fade.startPoint = CGPoint(x: 0.5, y: 0.5)
        fade.endPoint = CGPoint(x: 1.0, y: 1.0)
        scan.mask = fade
        root.addSublayer(scan)
    }
}

private final class CapsuleButton: NSButton {
    enum Style {
        case accent
        case secondary
        case subtle
        case danger
    }

    private let style: Style
    private var isHovered = false
    private var trackingArea: NSTrackingArea?

    init(title: String, style: Style, target: AnyObject?, action: Selector) {
        self.style = style
        super.init(frame: .zero)
        self.title = title
        self.target = target
        self.action = action
        isBordered = false
        bezelStyle = .regularSquare
        // Somebody using the keyboard sees where they are.
        focusRingType = .exterior
        wantsLayer = true
        layer?.cornerRadius = 10
        layer?.cornerCurve = .continuous
        updateAppearance()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override var intrinsicContentSize: NSSize {
        let base = super.intrinsicContentSize
        return NSSize(width: base.width + 28, height: 36)
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let existing = trackingArea {
            removeTrackingArea(existing)
        }
        let options: NSTrackingArea.Options = [.mouseEnteredAndExited, .activeInActiveApp]
        let area = NSTrackingArea(rect: bounds, options: options, owner: self, userInfo: nil)
        addTrackingArea(area)
        trackingArea = area
    }

    override func mouseEntered(with event: NSEvent) {
        isHovered = true
        NSAnimationContext.runAnimationGroup({ context in
            context.duration = 0.2
            context.allowsImplicitAnimation = true
            updateAppearance()
        }, completionHandler: nil)
    }

    override func mouseExited(with event: NSEvent) {
        isHovered = false
        NSAnimationContext.runAnimationGroup({ context in
            context.duration = 0.2
            context.allowsImplicitAnimation = true
            updateAppearance()
        }, completionHandler: nil)
    }

    private func updateAppearance() {
        let ink: NSColor
        let ground: NSColor
        switch style {
        case .accent:
            // The one thing most people are here for is the one that is filled.
            ink = .auraNight
            ground = isHovered ? NSColor.auraLavender.mixed(with: .white, by: 0.22) : .auraLavender
        case .secondary:
            ink = isHovered ? .auraInk : NSColor.auraInk.withAlphaComponent(0.78)
            ground = NSColor.white.withAlphaComponent(isHovered ? 0.13 : 0.07)
        case .subtle:
            ink = NSColor.auraInk.withAlphaComponent(isHovered ? 0.9 : 0.62)
            ground = NSColor.white.withAlphaComponent(isHovered ? 0.07 : 0.0)
        case .danger:
            // It stops her, so it is quiet until it is meant.
            let rose = NSColor(srgbRed: 0.961, green: 0.510, blue: 0.588, alpha: 1.0)
            ink = isHovered ? NSColor.white : rose
            ground = isHovered ? NSColor(srgbRed: 0.76, green: 0.20, blue: 0.32, alpha: 1.0) : rose.withAlphaComponent(0.0)
        }
        layer?.backgroundColor = ground.cgColor
        layer?.borderWidth = 0
        attributedTitle = NSAttributedString(string: title, attributes: [
            .font: NSFont.systemFont(ofSize: 13, weight: style == .accent ? .semibold : .medium),
            .foregroundColor: ink,
        ])
    }

    override var focusRingMaskBounds: NSRect { bounds }

    override func drawFocusRingMask() {
        NSBezierPath(roundedRect: bounds, xRadius: 10, yRadius: 10).fill()
    }
}

private final class CircleCloseButton: NSButton {
    private let cross = CAShapeLayer()
    private var isHovered = false
    private var trackingArea: NSTrackingArea?

    init(target: AnyObject?, action: Selector) {
        super.init(frame: .zero)
        self.target = target
        self.action = action
        title = ""
        isBordered = false
        focusRingType = .exterior
        wantsLayer = true
        layer?.cornerRadius = 11
        // Drawn rather than set in type, whose cross is never quite in the middle.
        cross.fillColor = nil
        cross.lineWidth = 1.5
        cross.lineCap = .round
        layer?.addSublayer(cross)
        updateAppearance()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override var intrinsicContentSize: NSSize {
        NSSize(width: 22, height: 22)
    }

    override func layout() {
        super.layout()
        cross.frame = bounds
        let box = bounds.insetBy(dx: 7, dy: 7)
        let path = CGMutablePath()
        path.move(to: CGPoint(x: box.minX, y: box.minY))
        path.addLine(to: CGPoint(x: box.maxX, y: box.maxY))
        path.move(to: CGPoint(x: box.minX, y: box.maxY))
        path.addLine(to: CGPoint(x: box.maxX, y: box.minY))
        cross.path = path
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let existing = trackingArea {
            removeTrackingArea(existing)
        }
        let options: NSTrackingArea.Options = [.mouseEnteredAndExited, .activeInActiveApp]
        let area = NSTrackingArea(rect: bounds, options: options, owner: self, userInfo: nil)
        addTrackingArea(area)
        trackingArea = area
    }

    override func mouseEntered(with event: NSEvent) {
        isHovered = true
        updateAppearance()
    }

    override func mouseExited(with event: NSEvent) {
        isHovered = false
        updateAppearance()
    }

    private func updateAppearance() {
        cross.strokeColor = NSColor.auraInk.withAlphaComponent(isHovered ? 0.95 : 0.52).cgColor
        layer?.backgroundColor = NSColor.white.withAlphaComponent(isHovered ? 0.13 : 0.0).cgColor
    }

    override var focusRingMaskBounds: NSRect { bounds }

    override func drawFocusRingMask() {
        NSBezierPath(ovalIn: bounds).fill()
    }
}

/// A borderless panel that is still allowed to hold keyboard focus.
///
/// AppKit decides `canBecomeKey` from the style mask, and a `.borderless`
/// window answers false no matter what else it is given. So the companion
/// chat — deliberately borderless, deliberately NOT `.nonactivatingPanel`
/// because it exists to be typed into — was ordered front by
/// `makeKeyAndOrderFront` and never became key. The composer rendered, took
/// clicks, and could not receive a single keystroke.
///
/// Reported live 2026-08-10: "i cant type in the mini chat".
///
/// Only the bubble stays non-keyable: it is a glyph you click, and taking
/// focus from whatever someone is working in is the one thing it must not do.
final class KeyablePanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

/// A pan recognizer that only claims drags beginning in a strip along the top
/// edge of its view.
///
/// The companion transcript has to stay selectable, so the whole surface
/// cannot be a drag handle. The page marked its title bar with
/// `-webkit-app-region: drag`, which is an Electron property that WKWebView
/// does not implement — the intended handle was never live on any surface.
final class TopStripPanGestureRecognizer: NSPanGestureRecognizer {
    /// Height in points of the draggable strip from the top edge. Zero drags
    /// from anywhere, which is what the bubble wants: it is all glyph.
    var topStrip: CGFloat = 0

    override func mouseDown(with event: NSEvent) {
        if topStrip > 0, let view {
            let point = view.convert(event.locationInWindow, from: nil)
            let distanceFromTop = view.isFlipped ? point.y : view.bounds.height - point.y
            if distanceFromTop > topStrip {
                state = .failed
                return
            }
        }
        super.mouseDown(with: event)
    }
}

/// Lets an app that is not in front hide the pointer. Without it CGDisplayHideCursor holds only while the app is in
/// front, and the launcher never is while she uses another app's window.
@_silgen_name("_CGSDefaultConnection")
private func _CGSDefaultConnection() -> Int32
@_silgen_name("CGSSetConnectionProperty")
private func CGSSetConnectionProperty(_ connection: Int32, _ target: Int32, _ key: CFString, _ value: CFTypeRef) -> Int32

final class AuraLauncherDelegate: NSObject, NSApplicationDelegate,
    WKScriptMessageHandler, NSWindowDelegate, WKUIDelegate {
    private static let showPrimaryWindowNotification = auraShowPrimaryWindowNotification

    private enum BadgeStyle {
        case violet
        case cyan
        case blue
        case emerald
        case rose

        var color: NSColor {
            switch self {
            case .violet, .blue:
                return .auraLavender
            case .cyan:
                return .auraTeal
            case .emerald:
                return NSColor(srgbRed: 0.384, green: 0.902, blue: 0.678, alpha: 1.0)
            case .rose:
                return NSColor(srgbRed: 0.961, green: 0.510, blue: 0.588, alpha: 1.0)
            }
        }
    }

    private let fileManager = FileManager.default
    private let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = bootPollTimeout
        config.timeoutIntervalForResource = bootPollTimeout + 0.5
        return URLSession(configuration: config)
    }()

    private var window: NSWindow!
    private var titleLabel: NSTextField!
    private var detailLabel: NSTextField!
    private var footerLabel: NSTextField!
    private var phaseBadge: PhaseLineView!
    private var progressIndicator: PixelMeterView!
    private var progressValueLabel: NSTextField!
    private var openLogsButton: NSButton!
    private var openDesktopButton: NSButton!
    private var openBrowserButton: NSButton!
    private var forceStopButton: NSButton!
    private var desktopWindow: NSWindow?
    private var desktopWebView: WKWebView?

    // ── the bubble ────────────────────────────────────────────────────
    //
    // When the desktop window closes, Aura is still running, and the bubble
    // is how she stays reachable without occupying the screen. It is a
    // non-activating floating panel: clicking it must not steal focus from
    // whatever the person is actually working in, because a companion that
    // pulls focus is an interruption even when it says nothing.
    private var bubblePanel: NSPanel?
    private var bubbleWebView: WKWebView?
    private var bubbleFrameObserver: Any?
    /// The desktop window has been opened and not yet closed. Minimised to
    /// the Dock or hidden with the app, it is still open.
    private var desktopWindowOpen = false
    private var pendingBubbleMoveSequence: Int?
    /// The surface the person last chose: "window", "companion", "bubble" or
    /// "hidden". The health poll repairs a window that was lost; a window the
    /// person closed, or her hidden from the bubble, is a choice it keeps.
    private var chosenSurface = "window"
    private var companionPanel: NSPanel?
    private var companionWebView: WKWebView?
    private var overlayWindow: NSWindow?
    private var overlayDismissWork: DispatchWorkItem?
    // Her hand on the desktop: a hue at the screen's edges and her neuron where
    // her pointer is, while she acts through the bridge (see noteDesktopAction).
    private var desktopHueWindow: NSWindow?
    private var desktopPointerWindow: NSWindow?
    // And a label at the top right of the screen saying it is her and what she is doing, as in her browser.
    private var desktopLabelWindow: NSWindow?
    private var desktopLabelActivity: NSTextField?
    // A ring spreading where a press of hers lands, as in her browser.
    private var desktopRippleWindow: NSWindow?
    private var desktopStretchLastActionAt: Date?
    private var desktopStretchLongestGap: TimeInterval = 0
    private var desktopStretchEndWork: DispatchWorkItem?
    // While her hand is on the desktop her neuron is the pointer: the system's arrow is hidden under it, and shown again
    // the moment the hardware reports a person's hand (see watchForThePersonsHand).
    private var systemPointerHiddenForHer = false
    private var personsHandMonitor: Any?
    // Screen-space anchors for a window drag in progress. Screen space, not
    // window space: the window moves WITH the cursor, so a translation measured
    // against the window nets to zero after the first step and the drag stalls.
    private var dragMouseAnchor: NSPoint?
    private var dragWindowAnchor: NSPoint?

    private var auraRoot: URL!
    private var launchScript: URL!
    private var pythonExecutable: URL!
    private var auraMainScript: URL!
    private var logFile: URL!
    private var lockDirectory: URL!
    private var bootMarkerFile: URL!
    private var bootBlockedFile: URL!
    private var terminalHandoffMarkerFile: URL!
    private var guiWindowMarkerFile: URL!
    private var spawnLockFile: URL!
    private var appInstanceLockFile: URL!
    private var nativeBridgeRequestDirectory: URL!
    private var nativeBridgeResponseDirectory: URL!
    private var launchProvenanceEnvironment: [String: String] = [:]
    private var appInstanceLockFD: Int32 = -1
    private let spawnedProcessesLock = NSLock()
    private var spawnedProcesses: [Process] = []

    private var pollTimer: Timer?
    private var highlightTimer: Timer?
    private var nativeBridgeTimer: Timer?
    private var isPolling = false
    private var nativeBridgeProcessing = false
    private var launchInFlight = false
    private var lastSnapshot: BootSnapshot?
    private var bundledSemver: String = ""
    private var bundledVersionLabel: String = ""
    private var forcedRelaunchAttempted = false
    private var autoDesktopOpenTriggered = false
    private var spawnedFreshRuntime = false
    private var explicitStopInProgress = false
    private let launchedAt = Date()
    private let staleMarkerWithoutRuntimeWindow: TimeInterval = 8.0
    private let terminalHandoffWindow: TimeInterval = 75.0
    private let guiWindowLaunchWindow: TimeInterval = 25.0

    /// Install the standard menu bar.
    ///
    /// LIVE DEFECT, 2026-08-03. Bryan reported that copy, paste and select-all
    /// do nothing in Aura's window. The app never built a menu bar, and on
    /// macOS ⌘C/⌘V/⌘X/⌘A reach a WKWebView through the Edit menu's key
    /// equivalents — an app with no Edit menu has no clipboard shortcuts at
    /// all. Nothing in the web content could have fixed it; the responder
    /// chain was never asked.
    ///
    /// These are the standard selectors, so they act on whatever has focus
    /// (the web view, a text field) exactly as every other Mac app behaves.
    private func installMenuBar() {
        let mainMenu = NSMenu()

        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu()
        let appName = ProcessInfo.processInfo.processName
        appMenu.addItem(
            withTitle: "Hide \(appName)",
            action: #selector(NSApplication.hide(_:)),
            keyEquivalent: "h",
        )
        let hideOthers = appMenu.addItem(
            withTitle: "Hide Others",
            action: #selector(NSApplication.hideOtherApplications(_:)),
            keyEquivalent: "h",
        )
        hideOthers.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(
            withTitle: "Show All",
            action: #selector(NSApplication.unhideAllApplications(_:)),
            keyEquivalent: "",
        )
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(
            withTitle: "Quit \(appName)",
            action: #selector(NSApplication.terminate(_:)),
            keyEquivalent: "q",
        )
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(
            withTitle: "Undo",
            action: Selector(("undo:")),
            keyEquivalent: "z",
        )
        let redo = editMenu.addItem(
            withTitle: "Redo",
            action: Selector(("redo:")),
            keyEquivalent: "z",
        )
        redo.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(NSMenuItem.separator())
        editMenu.addItem(
            withTitle: "Cut",
            action: #selector(NSText.cut(_:)),
            keyEquivalent: "x",
        )
        editMenu.addItem(
            withTitle: "Copy",
            action: #selector(NSText.copy(_:)),
            keyEquivalent: "c",
        )
        editMenu.addItem(
            withTitle: "Paste",
            action: #selector(NSText.paste(_:)),
            keyEquivalent: "v",
        )
        let pasteMatch = editMenu.addItem(
            withTitle: "Paste and Match Style",
            action: #selector(NSTextView.pasteAsPlainText(_:)),
            keyEquivalent: "v",
        )
        pasteMatch.keyEquivalentModifierMask = [.command, .option, .shift]
        editMenu.addItem(
            withTitle: "Delete",
            action: #selector(NSText.delete(_:)),
            keyEquivalent: "",
        )
        editMenu.addItem(
            withTitle: "Select All",
            action: #selector(NSText.selectAll(_:)),
            keyEquivalent: "a",
        )
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        let windowMenuItem = NSMenuItem()
        let windowMenu = NSMenu(title: "Window")
        windowMenu.addItem(
            withTitle: "Minimize",
            action: #selector(NSWindow.performMiniaturize(_:)),
            keyEquivalent: "m",
        )
        windowMenu.addItem(
            withTitle: "Zoom",
            action: #selector(NSWindow.performZoom(_:)),
            keyEquivalent: "",
        )
        windowMenuItem.submenu = windowMenu
        mainMenu.addItem(windowMenuItem)

        NSApp.mainMenu = mainMenu
        NSApp.windowsMenu = windowMenu
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        installMenuBar()
        do {
            try configurePaths()
        } catch {
            showFatalError(
                title: "Aura Launcher Error",
                detail: error.localizedDescription,
            )
            return
        }

        guard claimAppInstanceLock() else {
            return
        }

        DistributedNotificationCenter.default().addObserver(
            self,
            selector: #selector(handleShowPrimaryWindowNotification(_:)),
            name: Self.showPrimaryWindowNotification,
            object: nil,
        )

        buildWindow()
        renderTitle("Aura is waking up")
        renderStatus(
            detail: "Preparing the boot monitor…",
            footer: "You can keep this window open while Aura boots.",
            progress: 6.0,
            phase: "launcher online",
            badgeStyle: .violet,
        )
        window.center()
        window.makeKeyAndOrderFront(nil)
        window.orderFrontRegardless()
        activateLauncherSurface()
        NSApp.requestUserAttention(.informationalRequest)

        pollNow()
        pollTimer = Timer.scheduledTimer(withTimeInterval: pollInterval, repeats: true) { [weak self] _ in
            self?.pollNow()
        }
        nativeBridgeTimer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in
            self?.processNativeBridgeRequests()
        }
        // The bubble's own active cadence (interface/static/bubble.js, ACTIVE_POLL_MS).
        highlightTimer = Timer.scheduledTimer(withTimeInterval: 1.5, repeats: true) { [weak self] _ in
            self?.collectAHighlightWhileHerWindowIsUp()
        }
    }

    /// Draws a highlight she queued while her window is the surface.
    ///
    /// The bubble collects a queued highlight when it polls, and while her
    /// window is up the bubble is ordered out and does not poll, so a
    /// highlight asked for from her window was declined as having nowhere to
    /// be drawn (15 November 2026). The launcher reads her state itself then,
    /// as surface native-host (core/perception/ambient_presence.py).
    private func collectAHighlightWhileHerWindowIsUp() {
        guard desktopWindow?.isVisible == true, bubblePanel?.isVisible != true,
              let url = URL(string: "http://127.0.0.1:8000/api/ambient/state?surface=native-host") else { return }
        URLSession.shared.dataTask(with: url) { [weak self] data, _, _ in
            guard let self, let data,
                  let state = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let rect = state["highlight"] as? [String: Any] else { return }
            self.showHighlight(
                x: (rect["x"] as? Double) ?? 0,
                y: (rect["y"] as? Double) ?? 0,
                width: (rect["width"] as? Double) ?? 0,
                height: (rect["height"] as? Double) ?? 0,
                seconds: (rect["seconds"] as? Double) ?? 3.0
            )
        }.resume()
    }

    private func visibleInteractiveSurfaceExists() -> Bool {
        desktopWindow?.isVisible == true
            || window?.isVisible == true
            || companionPanel?.isVisible == true
    }

    /// Whether what is on screen is what the person chose.
    ///
    /// 14 November 2026, testing companion mode: her window was closed and
    /// was back within seconds, every time. The health poll reopened it
    /// whenever no interactive surface was visible, and the bubble is not one,
    /// so companion mode could not last past the next poll; hiding her from
    /// the bubble's menu was undone the same way.
    private func theSurfaceThePersonChoseIsUp() -> Bool {
        chosenSurface == "bubble" || chosenSurface == "hidden" || visibleInteractiveSurfaceExists()
    }

    /// Make an explicitly presented Aura surface the active application.
    ///
    /// `activate(ignoringOtherApps:)` stopped reliably taking foreground
    /// ownership after AppKit deprecated that contract in macOS 14. A window
    /// could be fully rendered and `isVisible == true` on another Space while
    /// the user remained on an empty desktop. Keep the compatibility call only
    /// for older systems and route every retained-window presentation through
    /// the supported application activation primitive.
    private func activateLauncherSurface() {
        if #available(macOS 14.0, *) {
            NSApp.activate()
        } else {
            NSApp.activate(ignoringOtherApps: true)
        }
    }

    private func publishAccessiblePrimaryWindow(_ primary: NSWindow) {
        primary.setAccessibilityElement(true)
        primary.setAccessibilityRole(.window)
        primary.setAccessibilitySubrole(.standardWindow)
        primary.setAccessibilityTitle(primary.title)
        primary.setAccessibilityMain(true)
        NSApp.setAccessibilityWindows([primary])
        NSApp.setAccessibilityMainWindow(primary)
        NSApp.setAccessibilityFocusedWindow(primary)
    }

    /// Restore the one full Aura surface from whatever lifecycle state AppKit
    /// left behind. The runtime owns continuity; windows are disposable views
    /// and must be reconstructible after close, process activation, or a stale
    /// retained-window reference.
    @discardableResult
    private func frontPrimaryWindow() -> Bool {
        if desktopWindow == nil && runtimeLockIndicatesLiveProcess() {
            openNativeDesktopWindow()
            return desktopWindow?.isVisible == true
        }

        guard let target = desktopWindow ?? window else {
            NSLog("Aura launcher could not restore a primary window: no retained surface")
            return false
        }
        if target.isMiniaturized {
            target.deminiaturize(nil)
        }
        if target === desktopWindow {
            // One presence on one surface: the bubble and the restrained chat
            // give way, as they do when the window is first opened.
            orderBubbleOut()
            hideCompanionChat(restoringBubble: false)
            desktopWindowOpen = true
            chosenSurface = "window"
            postAmbientMode("window")
        }
        publishAccessiblePrimaryWindow(target)
        target.makeKeyAndOrderFront(nil)
        target.orderFrontRegardless()
        activateLauncherSurface()
        NSApp.requestUserAttention(.informationalRequest)
        noteSurface("fronted the \(target === desktopWindow ? "desktop" : "launcher") window")
        return true
    }

    @objc private func handleShowPrimaryWindowNotification(_ notification: Notification) {
        if let targetPID = notification.userInfo?["target_pid"] as? NSNumber,
           targetPID.int32Value != ProcessInfo.processInfo.processIdentifier {
            return
        }
        frontPrimaryWindow()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        noteSurface("reopen asked, visible windows \(flag)")
        return frontPrimaryWindow()
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        noteSurface("became active")
        // A bubble click activates only after the restrained companion panel is
        // visible. An activation with no interactive surface means the window
        // lifecycle was lost and should be repaired, unless the person chose the
        // bubble or hid her: launcher-surfaces.log, 14 November 2026, 21:33:53Z,
        // her app became active with the bubble chosen (a screenshot taken
        // through desktop control) and her window was fronted over the window
        // the bubble was watching. A click on her Dock icon still brings her
        // window: that is a reopen, handled above.
        guard !theSurfaceThePersonChoseIsUp() else { return }
        frontPrimaryWindow()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    func applicationWillTerminate(_ notification: Notification) {
        // A direct launcher child belongs to this app lifecycle. Command-Q,
        // AppleScript quit, logout, and explicit stop must all reap it; an
        // attached pre-existing runtime is absent from spawnedProcesses.
        showSystemPointer()
        terminateSpawnedProcesses()
        DistributedNotificationCenter.default().removeObserver(self)
        releaseAppInstanceLock()
    }

    private func configurePaths() throws {
        guard let resourcesURL = Bundle.main.resourceURL else {
            throw NSError(domain: "AuraLauncher", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Bundle resources are missing.",
            ])
        }

        let rootFallback = resourcesURL.appendingPathComponent("aura-root-path")
        guard let rootText = try? String(contentsOf: rootFallback, encoding: .utf8) else {
            throw NSError(domain: "AuraLauncher", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "Aura root path is missing. Rebuild the launcher from the repo.",
            ])
        }
        let trimmedRoot = rootText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedRoot.isEmpty else {
            throw NSError(domain: "AuraLauncher", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Aura root path is empty. Rebuild the launcher from the repo.",
            ])
        }
        auraRoot = URL(fileURLWithPath: trimmedRoot, isDirectory: true)
            .resolvingSymlinksInPath()
            .standardizedFileURL

        let provenanceURL = resourcesURL.appendingPathComponent("aura-launch-provenance.json")
        guard let provenanceData = try? Data(contentsOf: provenanceURL),
              let provenance = try? JSONSerialization.jsonObject(with: provenanceData) as? [String: Any] else {
            throw NSError(domain: "AuraLauncher", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Aura launch provenance is missing or invalid. Rebuild the installed app.",
            ])
        }
        func requiredProvenanceString(_ key: String) throws -> String {
            let value = String(describing: provenance[key] ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !value.isEmpty else {
                throw NSError(domain: "AuraLauncher", code: 4, userInfo: [
                    NSLocalizedDescriptionKey: "Aura launch provenance is missing \(key). Rebuild the installed app.",
                ])
            }
            return value
        }
        let schema = try requiredProvenanceString("schema")
        guard schema == "aura.launch_provenance.v1" else {
            throw NSError(domain: "AuraLauncher", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Aura launch provenance uses an unsupported schema.",
            ])
        }
        let shellAssetsSHA256 = try requiredProvenanceString("shell_assets_sha256")
        let lowercaseHex = CharacterSet(charactersIn: "0123456789abcdef")
        guard shellAssetsSHA256.count == 64,
              shellAssetsSHA256.unicodeScalars.allSatisfy({ lowercaseHex.contains($0) }) else {
            throw NSError(domain: "AuraLauncher", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Aura launch provenance has an invalid runtime shell digest.",
            ])
        }
        let manifestRoot = URL(
            fileURLWithPath: try requiredProvenanceString("source_root"),
            isDirectory: true
        ).resolvingSymlinksInPath().standardizedFileURL
        guard manifestRoot.path == auraRoot.path else {
            throw NSError(domain: "AuraLauncher", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Aura.app source root does not match its signed launch manifest.",
            ])
        }
        guard let appExecutable = Bundle.main.executableURL?.resolvingSymlinksInPath() else {
            throw NSError(domain: "AuraLauncher", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Aura.app could not resolve its signed launcher executable.",
            ])
        }
        let bundleIdentifier = Bundle.main.bundleIdentifier ?? ""
        guard bundleIdentifier == "com.aura.desktop" else {
            throw NSError(domain: "AuraLauncher", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Aura.app bundle identity does not match com.aura.desktop.",
            ])
        }
        launchProvenanceEnvironment = [
            "AURA_LAUNCH_MANIFEST_PATH": provenanceURL.path,
            "AURA_LAUNCH_APP_EXECUTABLE": appExecutable.path,
            "AURA_LAUNCH_EXPECTED_ROOT": manifestRoot.path,
            "AURA_LAUNCH_EXPECTED_COMMIT": try requiredProvenanceString("commit_sha"),
            "AURA_LAUNCH_EXPECTED_BRANCH": try requiredProvenanceString("branch"),
            "AURA_LAUNCH_EXPECTED_WORKSPACE_SHA256": try requiredProvenanceString("workspace_state_sha256"),
            "AURA_LAUNCH_BUNDLE_ID": bundleIdentifier,
        ]
        let modelsPathFile = resourcesURL.appendingPathComponent("aura-models-path")
        guard let modelsPath = try? String(contentsOf: modelsPathFile, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines),
              !modelsPath.isEmpty else {
            throw NSError(domain: "AuraLauncher", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Aura's signed model inventory path is missing. Rebuild the installed app.",
            ])
        }
        let modelsURL = URL(fileURLWithPath: modelsPath, isDirectory: true).standardizedFileURL
        var isModelsDirectory: ObjCBool = false
        guard fileManager.fileExists(atPath: modelsURL.path, isDirectory: &isModelsDirectory),
              isModelsDirectory.boolValue,
              fileManager.isReadableFile(atPath: modelsURL.path) else {
            throw NSError(domain: "AuraLauncher", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Aura's signed model inventory is unavailable. Restore it or rebuild the installed app.",
            ])
        }
        launchProvenanceEnvironment["AURA_MODELS_DIR"] = modelsURL.path
        let fusedModelPathFile = resourcesURL.appendingPathComponent("aura-fused-model-path")
        if let fusedModelPath = try? String(contentsOf: fusedModelPathFile, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !fusedModelPath.isEmpty {
            let fusedModelURL = URL(
                fileURLWithPath: fusedModelPath,
                isDirectory: true
            ).standardizedFileURL
            var isFusedModelDirectory: ObjCBool = false
            if fileManager.fileExists(
                atPath: fusedModelURL.path,
                isDirectory: &isFusedModelDirectory
            ), isFusedModelDirectory.boolValue,
               fileManager.isReadableFile(atPath: fusedModelURL.path) {
                launchProvenanceEnvironment["AURA_FUSED_MODEL_ROOT"] = fusedModelURL.path
            }
        }
        let envPathFile = resourcesURL.appendingPathComponent("aura-env-path")
        if let envPath = try? String(contentsOf: envPathFile, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !envPath.isEmpty {
            let envURL = URL(fileURLWithPath: envPath).standardizedFileURL
            guard fileManager.isReadableFile(atPath: envURL.path) else {
                throw NSError(domain: "AuraLauncher", code: 4, userInfo: [
                    NSLocalizedDescriptionKey: "Aura's signed runtime configuration is unavailable. Restore it or rebuild the installed app.",
                ])
            }
            launchProvenanceEnvironment["AURA_ENV_FILE"] = envURL.path
        }

        launchScript = auraRoot.appendingPathComponent("launch_aura.sh")
        auraMainScript = auraRoot.appendingPathComponent("aura_main.py")
        pythonExecutable = try resolvePythonExecutable(resourcesURL: resourcesURL)

        let semverFile = resourcesURL.appendingPathComponent("aura-version")
        if let text = try? String(contentsOf: semverFile, encoding: .utf8) {
            bundledSemver = text.trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            bundledSemver = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? ""
        }

        let versionLabelFile = resourcesURL.appendingPathComponent("aura-version-full")
        if let text = try? String(contentsOf: versionLabelFile, encoding: .utf8) {
            bundledVersionLabel = text.trimmingCharacters(in: .whitespacesAndNewlines)
        }

        let auraHome = URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
            .appendingPathComponent(".aura", isDirectory: true)
        let logDirectory = auraHome.appendingPathComponent("logs", isDirectory: true)
        lockDirectory = auraHome.appendingPathComponent("locks", isDirectory: true)
        logFile = logDirectory.appendingPathComponent("desktop-launch.log")
        bootMarkerFile = lockDirectory.appendingPathComponent("desktop-app-launch.marker")
        terminalHandoffMarkerFile = lockDirectory.appendingPathComponent("desktop-terminal-launch.marker")
        guiWindowMarkerFile = lockDirectory.appendingPathComponent("desktop-gui-window.marker")
        bootBlockedFile = auraHome.appendingPathComponent("run", isDirectory: true)
            .appendingPathComponent("boot_blocked.json")
        spawnLockFile = lockDirectory.appendingPathComponent("desktop-app-launch.lock")
        appInstanceLockFile = lockDirectory.appendingPathComponent("desktop-app-instance.lock")
        let nativeBridgeDirectory = auraHome.appendingPathComponent("native_bridge", isDirectory: true)
        nativeBridgeRequestDirectory = nativeBridgeDirectory.appendingPathComponent("requests", isDirectory: true)
        nativeBridgeResponseDirectory = nativeBridgeDirectory.appendingPathComponent("responses", isDirectory: true)

        try fileManager.createDirectory(at: logDirectory, withIntermediateDirectories: true)
        try fileManager.createDirectory(at: lockDirectory, withIntermediateDirectories: true)
        try fileManager.createDirectory(at: nativeBridgeRequestDirectory, withIntermediateDirectories: true)
        try fileManager.createDirectory(at: nativeBridgeResponseDirectory, withIntermediateDirectories: true)
        if !fileManager.fileExists(atPath: logFile.path) {
            fileManager.createFile(atPath: logFile.path, contents: Data())
        }
    }

    private func claimAppInstanceLock() -> Bool {
        let fd = open(appInstanceLockFile.path, O_CREAT | O_RDWR, 0o644)
        guard fd != -1 else {
            return true
        }

        if flock(fd, LOCK_EX | LOCK_NB) != 0 {
            close(fd)
            activateExistingLauncherInstance()
            NSApp.terminate(nil)
            return false
        }

        appInstanceLockFD = fd
        ftruncate(fd, 0)
        let payload = "\(getpid())\n"
        _ = payload.withCString { pointer in
            write(fd, pointer, strlen(pointer))
        }
        fsync(fd)
        return true
    }

    private func releaseAppInstanceLock() {
        if appInstanceLockFD != -1 {
            flock(appInstanceLockFD, LOCK_UN)
            close(appInstanceLockFD)
            appInstanceLockFD = -1
        }
    }

    private func activateExistingLauncherInstance() {
        let currentPID = ProcessInfo.processInfo.processIdentifier
        let bundleID = Bundle.main.bundleIdentifier ?? "com.aura.desktop"
        let candidates = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
            .filter { $0.processIdentifier != currentPID }
        if let existing = candidates.first {
            existing.activate(options: [.activateAllWindows])
            DistributedNotificationCenter.default().postNotificationName(
                Self.showPrimaryWindowNotification,
                object: nil,
                userInfo: ["target_pid": existing.processIdentifier],
                deliverImmediately: true,
            )
        }
    }

    private func processNativeBridgeRequests() {
        if nativeBridgeProcessing {
            return
        }
        nativeBridgeProcessing = true
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            defer {
                DispatchQueue.main.async {
                    self?.nativeBridgeProcessing = false
                }
            }
            guard let self,
                  let requestDirectory = self.nativeBridgeRequestDirectory,
                  let responseDirectory = self.nativeBridgeResponseDirectory else {
                return
            }
            guard let files = try? self.fileManager.contentsOfDirectory(
                at: requestDirectory,
                includingPropertiesForKeys: nil,
                options: [.skipsHiddenFiles]
            ) else {
                return
            }
            for requestURL in files where requestURL.pathExtension == "json" {
                self.handleNativeBridgeRequest(
                    requestURL: requestURL,
                    responseDirectory: responseDirectory
                )
            }
        }
    }

    private func handleNativeBridgeRequest(requestURL: URL, responseDirectory: URL) {
        let requestID = requestURL.deletingPathExtension().lastPathComponent
        guard !requestID.isEmpty else {
            try? fileManager.removeItem(at: requestURL)
            return
        }
        var response: [String: Any]
        var status: Int32 = 0
        if let data = try? Data(contentsOf: requestURL),
           let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            let result = evaluateNativeDesktopBridge(payload: payload)
            response = result.0
            status = result.1
            let command = String(describing: payload["command"] ?? "").lowercased()
            if status == 0, Self.desktopInputCommands.contains(command) {
                // Where the act is made, where it says so; else where the system's pointer is after it. An act made
                // through an application's own tree does not move that pointer.
                let pointer = bridgePoint(payload, "x", "y") ?? CGEvent(source: nil)?.location
                let toward = bridgePoint(payload, "to_x", "to_y")
                let allowed = bridgeNumber(payload, "timeout", default: Self.desktopActionDefaultTimeout)
                let activity = (payload["activity"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                let glide = bridgeNumber(payload, "glide", default: Self.desktopGlide)
                let pressed = (payload["stage"] as? String) == "completed"
                    && Self.desktopPresses.contains((payload["act"] as? String) ?? "")
                DispatchQueue.main.async { [weak self] in
                    self?.noteDesktopAction(at: pointer, toward: toward, glide: glide, pressed: pressed,
                                            actionMayTake: allowed, activity: activity)
                }
            }
        } else {
            response = ["ok": false, "error": "invalid_bridge_payload"]
            status = 2
        }
        response["handled_by"] = "resident_aura_launcher"
        response["returncode"] = Int(status)
        let responseURL = responseDirectory.appendingPathComponent("\(requestID).json")
        let tmpURL = responseDirectory.appendingPathComponent(".\(requestID).json.tmp")
        if let data = try? JSONSerialization.data(withJSONObject: response, options: []) {
            do {
                try data.write(to: tmpURL, options: .atomic)
                if fileManager.fileExists(atPath: responseURL.path) {
                    try? fileManager.removeItem(at: responseURL)
                }
                try fileManager.moveItem(at: tmpURL, to: responseURL)
            } catch {
                try? fileManager.removeItem(at: tmpURL)
            }
        }
        try? fileManager.removeItem(at: requestURL)
    }

    // MARK: - Her hand on the desktop

    /// The bridge commands that act on the person's desktop.
    private static let desktopInputCommands: Set<String> = ["move", "click", "write", "press", "hotkey", "scroll", "note_action"]
    /// What one bridge action may take when its request does not say: the Python
    /// client's default (core/security/native_desktop_bridge.py, timeout=12.0).
    private static let desktopActionDefaultTimeout: TimeInterval = 12.0
    /// How far in from the screen's edges her hue reaches, in points: the same as
    /// in her browser (core/perception/browser_presence.js, HUE_REACH).
    private static let desktopHueReach: CGFloat = 22
    /// How long her neuron takes to glide from one place to the next where a request does not say: her browser's
    /// (core/perception/browser_presence.js, the cursor's transition), and the time her hand takes to drag or scroll
    /// (core/capabilities/her_hand_on_the_desktop.py, GLIDE_S).
    private static let desktopGlide: TimeInterval = 0.32
    /// The acts that land somewhere, and spread a ring there once made.
    private static let desktopPresses: Set<String> = ["click", "press", "choose"]

    /// Show that the desktop is in her hands, and where her pointer is.
    ///
    /// 8 November 2026, Bryan: her icon as her mouse, "just would help me
    /// identify where her mouse or clicker is at any given time. like you have
    /// when you control the os on both fronts". Her actions here move the real
    /// pointer, so her neuron is drawn where it is after each one, and gliding
    /// between them. A stretch of her actions keeps the hue up until she has
    /// been quiet for longer than her longest gap between actions in it, and
    /// never less than one action may take. Both windows are kept out of screen
    /// captures, hers included, and never take a click.
    private func noteDesktopAction(at pointer: CGPoint?, toward: CGPoint? = nil, glide: TimeInterval = desktopGlide,
                                   pressed: Bool = false, actionMayTake allowed: TimeInterval, activity: String? = nil) {
        let now = Date()
        if let last = desktopStretchLastActionAt {
            desktopStretchLongestGap = max(desktopStretchLongestGap, now.timeIntervalSince(last))
        }
        desktopStretchLastActionAt = now
        showDesktopHue()
        showDesktopLabel(activity)
        if let pointer {
            // A drag: to where it begins, then carried with what it drags, over the time the drag takes.
            moveDesktopPointer(to: pointer, glide: glide) { [weak self] in
                if let toward { self?.moveDesktopPointer(to: toward, glide: glide) }
            }
            if pressed { showDesktopRipple(at: pointer) }
            hideSystemPointerUnderHers()
        }
        watchForThePersonsHand()

        desktopStretchEndWork?.cancel()
        let end = DispatchWorkItem { [weak self] in self?.endDesktopStretch() }
        desktopStretchEndWork = end
        let hold = max(desktopStretchLongestGap, allowed)
        DispatchQueue.main.asyncAfter(deadline: .now() + hold, execute: end)
    }

    private func desktopOverlayWindow(frame: NSRect) -> NSWindow {
        let window = NSWindow(contentRect: frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = false
        window.ignoresMouseEvents = true
        window.level = .screenSaver
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle, .stationary]
        window.isReleasedWhenClosed = false
        // Not in any screen capture: her own looks at the screen must not see her mark.
        window.sharingType = .none
        window.alphaValue = 0
        return window
    }

    private func showDesktopHue() {
        guard let screen = NSScreen.screens.first else { return }
        let window = desktopHueWindow ?? {
            let created = desktopOverlayWindow(frame: screen.frame)
            let view = NSView(frame: NSRect(origin: .zero, size: screen.frame.size))
            view.wantsLayer = true
            view.autoresizingMask = [.width, .height]
            created.contentView = view
            desktopHueWindow = created
            return created
        }()
        window.setFrame(screen.frame, display: false)
        if let layer = window.contentView?.layer, layer.sublayers?.isEmpty ?? true {
            let size = screen.frame.size
            let reach = Self.desktopHueReach
            let violet = NSColor(calibratedRed: 0.60, green: 0.47, blue: 1.0, alpha: 0.62).cgColor
            let clear = NSColor(calibratedRed: 0.56, green: 0.42, blue: 1.0, alpha: 0).cgColor
            // Four bands, each from her violet at the edge to nothing `reach` in.
            let bands: [(CGRect, CGPoint, CGPoint)] = [
                (CGRect(x: 0, y: size.height - reach, width: size.width, height: reach), CGPoint(x: 0.5, y: 1), CGPoint(x: 0.5, y: 0)),
                (CGRect(x: 0, y: 0, width: size.width, height: reach), CGPoint(x: 0.5, y: 0), CGPoint(x: 0.5, y: 1)),
                (CGRect(x: 0, y: 0, width: reach, height: size.height), CGPoint(x: 0, y: 0.5), CGPoint(x: 1, y: 0.5)),
                (CGRect(x: size.width - reach, y: 0, width: reach, height: size.height), CGPoint(x: 1, y: 0.5), CGPoint(x: 0, y: 0.5)),
            ]
            for (frame, start, end) in bands {
                let band = CAGradientLayer()
                band.frame = frame
                band.colors = [violet, clear]
                band.startPoint = start
                band.endPoint = end
                layer.addSublayer(band)
            }
            if !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
                let breathe = CABasicAnimation(keyPath: "opacity")
                breathe.fromValue = 1.0
                breathe.toValue = 0.72
                breathe.duration = 2.4
                breathe.autoreverses = true
                breathe.repeatCount = .infinity
                breathe.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
                layer.add(breathe, forKey: "breathe")
            }
        }
        window.orderFrontRegardless()
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.25
            window.animator().alphaValue = 1
        }
    }

    /// Her name and what she is doing, top right of the screen below the menu bar, while the desktop is in her hands:
    /// the label her browser shows (core/perception/browser_presence.js), on the desktop. Bryan, 22 November 2026:
    /// the glyph, the "Aura is using the computer" tag and the border "help denote what she is doing vs what im
    /// doing", for all of her computer use.
    private func showDesktopLabel(_ activity: String?) {
        guard let screen = NSScreen.screens.first else { return }
        let height: CGFloat = 34
        let window = desktopLabelWindow ?? {
            let created = desktopOverlayWindow(frame: NSRect(x: 0, y: 0, width: 260, height: height))
            let panel = NSView(frame: NSRect(x: 0, y: 0, width: 260, height: height))
            panel.wantsLayer = true
            panel.autoresizingMask = [.width, .height]
            panel.layer?.backgroundColor = NSColor(calibratedRed: 0.09, green: 0.075, blue: 0.12, alpha: 0.96).cgColor
            panel.layer?.cornerRadius = 12
            panel.layer?.borderWidth = 1
            panel.layer?.borderColor = NSColor(calibratedRed: 0.68, green: 0.60, blue: 1.0, alpha: 0.25).cgColor
            let mark = NSImageView(frame: NSRect(x: 9, y: (height - 21) / 2, width: 21, height: 21))
            mark.imageScaling = .scaleProportionallyUpOrDown
            mark.image = NSImage(contentsOf: auraRoot.appendingPathComponent("interface/static/neuron_glyph.svg"))
            panel.addSubview(mark)
            let name = NSTextField(labelWithString: "Aura")
            name.font = NSFont.systemFont(ofSize: 12, weight: .semibold)
            name.textColor = NSColor(calibratedRed: 0.93, green: 0.91, blue: 0.96, alpha: 1)
            name.sizeToFit()
            name.frame.origin = NSPoint(x: 36, y: (height - name.frame.height) / 2)
            panel.addSubview(name)
            let doing = NSTextField(labelWithString: "")
            doing.font = NSFont.systemFont(ofSize: 12)
            doing.textColor = NSColor(calibratedRed: 0.84, green: 0.81, blue: 0.90, alpha: 1)
            doing.lineBreakMode = .byTruncatingTail
            doing.frame.origin = NSPoint(x: name.frame.maxX + 10, y: (height - name.frame.height) / 2)
            panel.addSubview(doing)
            desktopLabelActivity = doing
            created.contentView = panel
            desktopLabelWindow = created
            return created
        }()
        if let doing = desktopLabelActivity {
            if let activity { doing.stringValue = activity }
            if doing.stringValue.isEmpty { doing.stringValue = "using the computer" }
            doing.sizeToFit()
            doing.frame.size.width = min(doing.frame.width, 360)
            let width = doing.frame.maxX + 13
            let visible = screen.visibleFrame
            window.setFrame(NSRect(x: visible.maxX - width - 18, y: visible.maxY - height - 12, width: width,
                                   height: height), display: true)
        }
        window.orderFrontRegardless()
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.2
            window.animator().alphaValue = 1
        }
    }

    private func moveDesktopPointer(to pointer: CGPoint, glide: TimeInterval = desktopGlide,
                                    then: (() -> Void)? = nil) {
        // Bridge points are global, from the top-left of the main screen; windows
        // are placed from its bottom-left.
        let mainHeight = NSScreen.screens.first?.frame.height ?? 0
        let side: CGFloat = 30
        let frame = NSRect(x: pointer.x - side / 2, y: mainHeight - pointer.y - side / 2, width: side, height: side)
        let appearing = desktopPointerWindow == nil || (desktopPointerWindow?.alphaValue ?? 0) < 0.5
        let window = desktopPointerWindow ?? {
            let created = desktopOverlayWindow(frame: frame)
            let view = NSImageView(frame: NSRect(x: 0, y: 0, width: side, height: side))
            view.imageScaling = .scaleProportionallyUpOrDown
            view.image = NSImage(contentsOf: auraRoot.appendingPathComponent("interface/static/neuron_glyph.svg"))
            view.wantsLayer = true
            view.shadow = {
                let glow = NSShadow()
                glow.shadowColor = NSColor(calibratedRed: 0.70, green: 0.60, blue: 1.0, alpha: 0.8)
                glow.shadowBlurRadius = 5
                glow.shadowOffset = .zero
                return glow
            }()
            created.contentView = view
            desktopPointerWindow = created
            return created
        }()
        if appearing || window.frame == frame {
            window.setFrame(frame, display: true)
            then?()
        } else {
            NSAnimationContext.runAnimationGroup({ context in
                context.duration = glide
                // Her browser's curve (browser_presence.js): quick away, slow into the place.
                context.timingFunction = CAMediaTimingFunction(controlPoints: 0.2, 0.8, 0.2, 1)
                window.animator().setFrame(frame, display: true)
            }, completionHandler: then)
        }
        window.orderFrontRegardless()
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.2
            window.animator().alphaValue = 1
        }
    }

    /// A ring spreading where a press of hers lands and fading, as her browser draws it (browser_presence.js, the
    /// ripple): from half her neuron's size to more than twice it, in 0.6 seconds.
    private func showDesktopRipple(at point: CGPoint) {
        let mainHeight = NSScreen.screens.first?.frame.height ?? 0
        let side: CGFloat = 30
        let reach = side * 2.2
        let frame = NSRect(x: point.x - reach / 2, y: mainHeight - point.y - reach / 2, width: reach, height: reach)
        let window = desktopRippleWindow ?? {
            let created = desktopOverlayWindow(frame: frame)
            let view = NSView(frame: NSRect(x: 0, y: 0, width: reach, height: reach))
            view.wantsLayer = true
            let ring = CAShapeLayer()
            ring.frame = view.bounds
            ring.path = CGPath(ellipseIn: CGRect(x: (reach - side) / 2, y: (reach - side) / 2, width: side, height: side),
                               transform: nil)
            ring.fillColor = nil
            ring.strokeColor = NSColor(calibratedRed: 0.79, green: 0.72, blue: 1.0, alpha: 1).cgColor
            ring.lineWidth = 1.5
            ring.opacity = 0
            view.layer?.addSublayer(ring)
            created.contentView = view
            desktopRippleWindow = created
            return created
        }()
        window.setFrame(frame, display: false)
        window.alphaValue = 1
        window.orderFrontRegardless()
        guard let ring = window.contentView?.layer?.sublayers?.first as? CAShapeLayer,
              !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion else { return }
        let grow = CABasicAnimation(keyPath: "transform.scale")
        grow.fromValue = 0.5
        grow.toValue = 2.2
        let fade = CABasicAnimation(keyPath: "opacity")
        fade.fromValue = 0.9
        fade.toValue = 0
        let spread = CAAnimationGroup()
        spread.animations = [grow, fade]
        spread.duration = 0.6
        spread.timingFunction = CAMediaTimingFunction(name: .easeOut)
        ring.removeAllAnimations()
        ring.add(spread, forKey: "ripple")
    }

    /// Her neuron as the pointer itself. Bryan, 4 December 2026: her icon was behind the mouse "instead of being it".
    /// A window cannot be drawn above the system's arrow, so the arrow is hidden while her hand is on the desktop.
    private func hideSystemPointerUnderHers() {
        guard !systemPointerHiddenForHer else { return }
        let connection = _CGSDefaultConnection()
        _ = CGSSetConnectionProperty(connection, connection, "SetsCursorInBackground" as CFString, kCFBooleanTrue)
        if CGDisplayHideCursor(CGMainDisplayID()) == .success {
            systemPointerHiddenForHer = true
        }
    }

    private func showSystemPointer() {
        guard systemPointerHiddenForHer else { return }
        CGDisplayShowCursor(CGMainDisplayID())
        systemPointerHiddenForHer = false
    }

    /// The person's own hand on the mouse or the keys ends her mark at once, and their arrow is back where they look
    /// for it. An event she posts carries the process that posted it (measured 4 December 2026: her runtime's pid,
    /// source state 0); the hardware's carry none, or the hardware's own state.
    private func watchForThePersonsHand() {
        guard personsHandMonitor == nil else { return }
        let mask: NSEvent.EventTypeMask = [.mouseMoved, .leftMouseDown, .rightMouseDown, .otherMouseDown,
                                           .leftMouseDragged, .rightMouseDragged, .scrollWheel, .keyDown]
        personsHandMonitor = NSEvent.addGlobalMonitorForEvents(matching: mask) { [weak self] event in
            guard let posted = event.cgEvent else { return }
            let poster = posted.getIntegerValueField(.eventSourceUnixProcessID)
            let state = posted.getIntegerValueField(.eventSourceStateID)
            guard poster == 0 || state == Int64(CGEventSourceStateID.hidSystemState.rawValue) else { return }
            DispatchQueue.main.async {
                self?.desktopStretchEndWork?.cancel()
                self?.endDesktopStretch()
            }
        }
    }

    private func endDesktopStretch() {
        showSystemPointer()
        if let monitor = personsHandMonitor {
            NSEvent.removeMonitor(monitor)
            personsHandMonitor = nil
        }
        desktopStretchLastActionAt = nil
        desktopStretchLongestGap = 0
        for window in [desktopHueWindow, desktopPointerWindow, desktopLabelWindow, desktopRippleWindow].compactMap({ $0 }) {
            NSAnimationContext.runAnimationGroup({ context in
                context.duration = 0.6
                window.animator().alphaValue = 0
            }, completionHandler: {
                if window.alphaValue < 0.01 { window.orderOut(nil) }
            })
        }
    }

    private func buildWindow() {
        let frame = NSRect(x: 0, y: 0, width: 760, height: 430)
        window = NSWindow(
            contentRect: frame,
            // The ground runs to the window's edge, with no bar of nothing above it.
            styleMask: [.titled, .closable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "Aura"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.backgroundColor = .clear
        window.isOpaque = false
        window.hasShadow = true
        window.standardWindowButton(.closeButton)?.isHidden = true
        window.standardWindowButton(.miniaturizeButton)?.isHidden = true
        window.standardWindowButton(.zoomButton)?.isHidden = true

        // One surface with everything on it. It was five panels, four deep, each with a border and a radius of its own.
        let contentView = LauncherBackgroundView(frame: frame)
        window.contentView = contentView
        window.collectionBehavior.insert(.moveToActiveSpace)
        publishAccessiblePrimaryWindow(window)

        let margin: CGFloat = 40

        let closeButton = CircleCloseButton(target: self, action: #selector(closeLauncher))
        closeButton.translatesAutoresizingMaskIntoConstraints = false
        closeButton.setAccessibilityLabel("Close")
        contentView.addSubview(closeButton)

        let versionLabel = NSTextField(labelWithString: "")
        versionLabel.translatesAutoresizingMaskIntoConstraints = false
        // Her name is in the lockup, so this is what comes after it.
        let versionText = bundledVersionLabel.isEmpty ? "Live workspace"
            : bundledVersionLabel.replacingOccurrences(of: "Aura Luna ", with: "")
        versionLabel.attributedStringValue = NSAttributedString(string: versionText.uppercased(), attributes: [
            .font: NSFont.monospacedSystemFont(ofSize: 9.5, weight: .medium), .kern: 1.6,
            .foregroundColor: NSColor.auraInk.withAlphaComponent(0.52),
        ])
        contentView.addSubview(versionLabel)

        // Her own mark, a neuron whose spikes ride its real paths, with nothing around it but its light.
        let sigilLight = SigilLightView()
        contentView.addSubview(sigilLight)
        let iconPlate = AuraSigilView(diameter: 176)
        contentView.addSubview(iconPlate)

        // The brand lockup, scanline-cut and in the web splash's two colours.
        let auraWord = ScanlineWordmarkView(
            text: "AURA",
            tint: NSColor(srgbRed: 0.816, green: 0.639, blue: 1.0, alpha: 1.0),
            glow: NSColor(srgbRed: 0.616, green: 0.290, blue: 0.945, alpha: 1.0),
            pointSize: 34
        )
        let lunaWord = ScanlineWordmarkView(
            text: "LUNA",
            tint: NSColor(srgbRed: 0.604, green: 0.871, blue: 0.961, alpha: 1.0),
            glow: NSColor(srgbRed: 0.0, green: 0.714, blue: 0.910, alpha: 1.0),
            pointSize: 34
        )
        contentView.addSubview(auraWord)
        contentView.addSubview(lunaWord)

        titleLabel = NSTextField(labelWithString: "Aura is waking up")
        titleLabel.translatesAutoresizingMaskIntoConstraints = false
        titleLabel.font = NSFont.systemFont(ofSize: 24, weight: .semibold)
        titleLabel.textColor = .auraInk
        titleLabel.maximumNumberOfLines = 2
        titleLabel.lineBreakMode = .byWordWrapping

        detailLabel = NSTextField(wrappingLabelWithString: "Preparing the boot monitor…")
        detailLabel.translatesAutoresizingMaskIntoConstraints = false
        detailLabel.font = NSFont.systemFont(ofSize: 14, weight: .regular)
        detailLabel.textColor = NSColor.auraInk.withAlphaComponent(0.72)
        detailLabel.maximumNumberOfLines = 3
        detailLabel.lineBreakMode = .byWordWrapping

        phaseBadge = PhaseLineView("Launching")

        progressValueLabel = NSTextField(labelWithString: "6%")
        progressValueLabel.translatesAutoresizingMaskIntoConstraints = false
        progressValueLabel.font = NSFont.monospacedDigitSystemFont(ofSize: 13, weight: .semibold)
        progressValueLabel.textColor = NSColor.auraInk
        progressValueLabel.alignment = .right
        // The meter says it to a screen reader.
        progressValueLabel.setAccessibilityElement(false)

        progressIndicator = PixelMeterView()
        progressIndicator.translatesAutoresizingMaskIntoConstraints = false
        progressIndicator.progress = 6

        footerLabel = NSTextField(wrappingLabelWithString: "You can keep this window open while Aura starts.")
        footerLabel.translatesAutoresizingMaskIntoConstraints = false
        footerLabel.font = NSFont.systemFont(ofSize: 12, weight: .regular)
        footerLabel.textColor = NSColor.auraInk.withAlphaComponent(0.58)
        footerLabel.maximumNumberOfLines = 2
        footerLabel.lineBreakMode = .byWordWrapping

        let copy = NSStackView(views: [titleLabel, detailLabel])
        copy.translatesAutoresizingMaskIntoConstraints = false
        copy.orientation = .vertical
        copy.alignment = .leading
        copy.spacing = 6
        contentView.addSubview(copy)

        for view in [phaseBadge, progressValueLabel, progressIndicator, footerLabel] as [NSView] {
            contentView.addSubview(view)
        }

        openDesktopButton = CapsuleButton(title: "Open Aura", style: .accent, target: self, action: #selector(openDesktopWindow))
        openBrowserButton = CapsuleButton(title: "Open Browser", style: .secondary, target: self, action: #selector(openBrowser))
        openLogsButton = CapsuleButton(title: "Open Logs", style: .secondary, target: self, action: #selector(openLogs))
        forceStopButton = CapsuleButton(title: "Force Stop", style: .danger, target: self, action: #selector(forceStopAura))
        for button in [openDesktopButton, openBrowserButton, openLogsButton, forceStopButton] as [NSView] {
            button.translatesAutoresizingMaskIntoConstraints = false
            contentView.addSubview(button)
        }

        // The meter is placed from the buttons up, with room for two lines between them, and her mark is in the middle of
        // what is left above it. So nothing moves as her words change, and the meter stays under them and under her mark.
        let stage = NSLayoutGuide()
        contentView.addLayoutGuide(stage)
        let progressBelowBadge = progressIndicator.topAnchor.constraint(equalTo: phaseBadge.bottomAnchor, constant: 12)
        let progressBelowIcon = phaseBadge.topAnchor.constraint(greaterThanOrEqualTo: iconPlate.bottomAnchor, constant: 12)

        NSLayoutConstraint.activate([
            stage.topAnchor.constraint(equalTo: closeButton.bottomAnchor),
            stage.bottomAnchor.constraint(equalTo: phaseBadge.topAnchor),

            // Its cross, and not the round it is in, begins where everything below it does.
            closeButton.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: margin - 7),
            closeButton.topAnchor.constraint(equalTo: contentView.topAnchor, constant: 20),

            versionLabel.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -margin),
            versionLabel.centerYAnchor.constraint(equalTo: closeButton.centerYAnchor),

            iconPlate.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: margin + 6),
            iconPlate.centerYAnchor.constraint(equalTo: stage.centerYAnchor),

            sigilLight.centerXAnchor.constraint(equalTo: iconPlate.centerXAnchor),
            sigilLight.centerYAnchor.constraint(equalTo: iconPlate.centerYAnchor),
            sigilLight.widthAnchor.constraint(equalToConstant: 300),
            sigilLight.heightAnchor.constraint(equalToConstant: 300),

            // The wordmark keeps room round its letters for their glow, so it is set back to where they begin.
            auraWord.leadingAnchor.constraint(equalTo: copy.leadingAnchor, constant: -9),
            auraWord.topAnchor.constraint(equalTo: iconPlate.topAnchor, constant: 18),
            lunaWord.leadingAnchor.constraint(equalTo: auraWord.trailingAnchor, constant: -6),
            lunaWord.centerYAnchor.constraint(equalTo: auraWord.centerYAnchor),

            copy.leadingAnchor.constraint(equalTo: iconPlate.trailingAnchor, constant: 40),
            copy.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -margin),
            copy.topAnchor.constraint(equalTo: auraWord.bottomAnchor, constant: 6),

            phaseBadge.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: margin - 2),
            phaseBadge.trailingAnchor.constraint(lessThanOrEqualTo: progressValueLabel.leadingAnchor, constant: -16),
            progressBelowIcon,
            phaseBadge.topAnchor.constraint(greaterThanOrEqualTo: copy.bottomAnchor, constant: 12),

            progressValueLabel.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -margin),
            progressValueLabel.centerYAnchor.constraint(equalTo: phaseBadge.centerYAnchor),

            progressIndicator.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: margin),
            progressIndicator.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -margin),
            progressBelowBadge,
            progressIndicator.heightAnchor.constraint(equalToConstant: 10),
            progressIndicator.bottomAnchor.constraint(equalTo: openDesktopButton.topAnchor, constant: -60),

            footerLabel.leadingAnchor.constraint(equalTo: progressIndicator.leadingAnchor),
            footerLabel.trailingAnchor.constraint(equalTo: progressIndicator.trailingAnchor),
            footerLabel.topAnchor.constraint(equalTo: progressIndicator.bottomAnchor, constant: 12),
            footerLabel.bottomAnchor.constraint(lessThanOrEqualTo: openDesktopButton.topAnchor, constant: -14),

            openDesktopButton.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: margin),
            openDesktopButton.bottomAnchor.constraint(equalTo: contentView.bottomAnchor, constant: -28),
            openBrowserButton.leadingAnchor.constraint(equalTo: openDesktopButton.trailingAnchor, constant: 8),
            openBrowserButton.centerYAnchor.constraint(equalTo: openDesktopButton.centerYAnchor),
            openLogsButton.leadingAnchor.constraint(equalTo: openBrowserButton.trailingAnchor, constant: 8),
            openLogsButton.centerYAnchor.constraint(equalTo: openDesktopButton.centerYAnchor),
            // Its words end where everything else does, since it has no ground until it is meant.
            forceStopButton.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -margin + 17),
            forceStopButton.centerYAnchor.constraint(equalTo: openDesktopButton.centerYAnchor),
        ])
    }

    private func resolvePythonExecutable(resourcesURL: URL) throws -> URL {
        let runtimePathFile = resourcesURL.appendingPathComponent("aura-python-path")
        guard let runtimePath = try? String(contentsOf: runtimePathFile, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines),
              !runtimePath.isEmpty else {
            throw NSError(domain: "AuraLauncher", code: 5, userInfo: [
                NSLocalizedDescriptionKey: "Aura.app has no signed repository Python path. Rebuild the installed app.",
            ])
        }
        let candidate = URL(fileURLWithPath: runtimePath)
            .standardizedFileURL
        guard fileManager.isExecutableFile(atPath: candidate.path) else {
            throw NSError(domain: "AuraLauncher", code: 5, userInfo: [
                NSLocalizedDescriptionKey: "Aura's signed repository Python runtime is unavailable. Restore the repo environment or rebuild the installed app.",
            ])
        }
        return candidate
    }

    private func baseAuraEnvironment() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let fallbackPath = "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        if let currentPath = env["PATH"], !currentPath.isEmpty {
            env["PATH"] = currentPath + ":" + fallbackPath
        } else {
            env["PATH"] = fallbackPath
        }
        env["AURA_ATTACH_LAUNCHER"] = "0"
        // A normal app launch is always the full runtime.  Do not inherit a
        // stale recovery-only flag from launchd, Terminal, or a previous
        // diagnostic session.
        env.removeValue(forKey: "AURA_SAFE_BOOT_DESKTOP")
        env.removeValue(forKey: "AURA_AUTO_LISTEN")
        // Same rule for diagnostic reply-repair switches. A normal user launch
        // should recover through one RAM-gated same-worker Cortex retry instead
        // of inheriting a stale "disable repair" flag and failing closed.
        env.removeValue(forKey: "AURA_DESKTOP_ALLOW_SECONDARY_MODEL_REPAIR")
        env["AURA_LOCAL_BACKEND"] = "mlx"
        env["AURA_LAUNCHED_FROM_APP"] = "1"
        env["AURA_NATIVE_BRIDGE_PID"] = String(ProcessInfo.processInfo.processIdentifier)
        env["AURA_DESKTOP_RESOURCE_GUARD"] = "1"
        env["AURA_ENABLE_BACKGROUND_COGNITION"] = "1"
        env["AURA_ENABLE_DESKTOP_BACKGROUND_LOCAL_LLM"] = "1"
        // The installed desktop is Aura's sovereign local operator profile.
        // Promotion still has to pass the existing quarantine, validation,
        // holdout, and rollback gates.
        env["AURA_ALLOW_RUNTIME_SELF_MODIFICATION"] = "1"
        env["AURA_ALLOW_AUTONOMOUS_PATCH_PROMOTION"] = "1"
        env["AURA_ALLOW_REPAIR_LAB_SOURCE_PROMOTION"] = "1"
        // Resident model assets are source-bound and local. Keep desktop boot
        // deterministic and free of implicit Hugging Face network traffic.
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["AURA_BACKGROUND_BOOT_GRACE_S"] = "60"
        env["AURA_EAGER_LOCAL_SENSORY_BOOT"] = "1"
        env["AURA_EAGER_CORTEX_WARMUP"] = "0"
        env["AURA_DEFERRED_CORTEX_PREWARM"] = "1"
        env["AURA_DESKTOP_METAL_CACHE_RATIO"] = "0.06"
        env["AURA_DESKTOP_METAL_CACHE_CAP_GB"] = "4"
        env["AURA_DESKTOP_MLX_MEMORY_RATIO"] = "0.54"
        env["AURA_DESKTOP_MLX_MEMORY_CAP_GB"] = "34"
        env["AURA_DESKTOP_MLX_MEMORY_FLOOR_GB"] = "18"
        env["AURA_DESKTOP_PROCESS_RSS_RATIO"] = "0.81"
        env["AURA_DESKTOP_PROCESS_RSS_CAP_GB"] = "56"
        env["AURA_DESKTOP_HOST_RESERVE_RATIO"] = "0.18"
        env["AURA_DESKTOP_HOST_RESERVE_FLOOR_GB"] = "8"
        env["AURA_DESKTOP_PROCESS_RSS_FLOOR_GB"] = "24"
        env["AURA_PROCESS_RSS_LIMIT_GB"] = "auto"
        env["AURA_MEMWATCH_SOFT_MB"] = "auto"
        env["AURA_MEMWATCH_HARD_MB"] = "auto"
        env["AURA_MEMWATCH_LETHAL_MB"] = "auto"
        env["AURA_MEMORY_SENTINEL_INTERVAL_S"] = "0.5"
        env["AURA_GOVERNOR_PRUNE_MB"] = "auto"
        env["AURA_GOVERNOR_UNLOAD_MB"] = "auto"
        env["AURA_GOVERNOR_CRITICAL_MB"] = "auto"
        env["AURA_LOCAL_RUNTIME_SINGLETON"] = "1"
        env["AURA_LOCAL_PARALLEL_SLOTS"] = "1"
        env["AURA_ENABLE_LOCAL_DEEP_SOLVER"] = "0"
        // The load floors come from the checkpoint on disk (weights x 1.2 + 1GB): the 24 and 52 here were the 32B
        // and 72B of 2026, and held her 14GB cortex and 8GB brainstem to them.
        env["AURA_MLX_32B_LOAD_MIN_AVAILABLE_GB"] = "auto"
        env["AURA_MLX_32B_PROJECTED_FOOTPRINT_GB"] = "auto"
        env["AURA_MLX_32B_PROCESS_RESERVE_GB"] = "3"
        env["AURA_MLX_72B_LOAD_MIN_AVAILABLE_GB"] = "auto"
        env["AURA_MLX_72B_PROJECTED_FOOTPRINT_GB"] = "auto"
        env["AURA_MLX_72B_PROCESS_RESERVE_GB"] = "5"
        env["AURA_FOREGROUND_CHAT_MAX_TOKENS"] = "2048"
        env["AURA_EXTERNAL_GUI_OWNER"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"
        env["OBJC_PRINT_LOAD_METHODS"] = "NO"
        for (key, value) in launchProvenanceEnvironment {
            env[key] = value
        }
        return env
    }

    private func shellQuoted(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\"'\"'") + "'"
    }

    private func normalizedDirectCLIArguments(_ arguments: [String]) -> [String] {
        arguments.map { argument in
            switch argument {
            case "--open-gui-window":
                return "--gui-window"
            default:
                return argument
            }
        }
    }

    private func requiresProtectedFolderFallback() -> Bool {
        let home = NSHomeDirectory()
        let protectedRoots = [
            "\(home)/Desktop",
            "\(home)/Documents",
            "\(home)/Downloads",
        ]
        return protectedRoots.contains { auraRoot.path.hasPrefix($0 + "/") || auraRoot.path == $0 }
    }

    private func terminalLaunchScriptURL() -> URL {
        lockDirectory.appendingPathComponent("desktop-terminal-launch.command")
    }

    private func spawnViaTerminal(arguments: [String]) throws {
        guard fileManager.fileExists(atPath: launchScript.path) else {
            throw NSError(domain: "AuraLauncher", code: 6, userInfo: [
                NSLocalizedDescriptionKey: "launch_aura.sh is missing from the Aura repo.",
            ])
        }

        let pieces = [shellQuoted(launchScript.path)] + arguments.map(shellQuoted)
        let provenanceExports = launchProvenanceEnvironment
            .sorted { $0.key < $1.key }
            .map { "export \($0.key)=\(shellQuoted($0.value))" }
            .joined(separator: "\n")
        let helperScript = """
        #!/bin/bash
        cd \(shellQuoted(auraRoot.path))
        \(provenanceExports)
        export AURA_ATTACH_LAUNCHER=0
        export AURA_LOCAL_BACKEND=mlx
        export AURA_LAUNCHED_FROM_APP=1
        export AURA_DESKTOP_RESOURCE_GUARD=1
        export AURA_SAFE_BOOT_DESKTOP=0
        export AURA_ENABLE_BACKGROUND_COGNITION=1
        export AURA_ENABLE_DESKTOP_BACKGROUND_LOCAL_LLM=1
        export AURA_BACKGROUND_BOOT_GRACE_S=60
        export AURA_EAGER_LOCAL_SENSORY_BOOT=1
        export AURA_EXTERNAL_GUI_OWNER=1
        export AURA_EAGER_CORTEX_WARMUP=0
        export AURA_DEFERRED_CORTEX_PREWARM=1
        export AURA_DESKTOP_METAL_CACHE_RATIO=0.06
        export AURA_DESKTOP_METAL_CACHE_CAP_GB=4
        export AURA_DESKTOP_MLX_MEMORY_RATIO=0.54
        export AURA_DESKTOP_MLX_MEMORY_CAP_GB=34
        export AURA_DESKTOP_MLX_MEMORY_FLOOR_GB=18
        export AURA_DESKTOP_PROCESS_RSS_RATIO=0.81
        export AURA_DESKTOP_PROCESS_RSS_CAP_GB=56
        export AURA_DESKTOP_HOST_RESERVE_RATIO=0.18
        export AURA_DESKTOP_HOST_RESERVE_FLOOR_GB=8
        export AURA_DESKTOP_PROCESS_RSS_FLOOR_GB=24
        export AURA_PROCESS_RSS_LIMIT_GB=auto
        export AURA_MEMWATCH_SOFT_MB=auto
        export AURA_MEMWATCH_HARD_MB=auto
        export AURA_MEMWATCH_LETHAL_MB=auto
        export AURA_MEMORY_SENTINEL_INTERVAL_S=0.5
        export AURA_GOVERNOR_PRUNE_MB=auto
        export AURA_GOVERNOR_UNLOAD_MB=auto
        export AURA_GOVERNOR_CRITICAL_MB=auto
        export AURA_LOCAL_RUNTIME_SINGLETON=1
        export AURA_LOCAL_PARALLEL_SLOTS=1
        export AURA_ENABLE_LOCAL_DEEP_SOLVER=0
        export AURA_MLX_32B_LOAD_MIN_AVAILABLE_GB=auto
        export AURA_MLX_32B_PROJECTED_FOOTPRINT_GB=auto
        export AURA_MLX_32B_PROCESS_RESERVE_GB=3
        export AURA_MLX_72B_LOAD_MIN_AVAILABLE_GB=auto
        export AURA_MLX_72B_PROJECTED_FOOTPRINT_GB=auto
        export AURA_MLX_72B_PROCESS_RESERVE_GB=5
        export AURA_FOREGROUND_CHAT_MAX_TOKENS=2048
        \(pieces.joined(separator: " "))
        """
        let helperURL = terminalLaunchScriptURL()
        try helperScript.write(to: helperURL, atomically: true, encoding: .utf8)
        try fileManager.setAttributes([.posixPermissions: 0o755], ofItemAtPath: helperURL.path)
        writeTerminalHandoffMarker()

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        proc.arguments = ["-a", "Terminal", helperURL.path]
        proc.currentDirectoryURL = auraRoot
        proc.environment = baseAuraEnvironment()
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        try proc.run()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            throw NSError(
                domain: "AuraLauncher",
                code: 7,
                userInfo: [NSLocalizedDescriptionKey: "Terminal handoff failed with status \(proc.terminationStatus)."]
            )
        }
    }


    private func spawnDetachedViaShell(arguments: [String]) throws {
        guard fileManager.fileExists(atPath: launchScript.path) else {
            throw NSError(domain: "AuraLauncher", code: 6, userInfo: [
                NSLocalizedDescriptionKey: "launch_aura.sh is missing from the Aura repo.",
            ])
        }

        writeTerminalHandoffMarker()
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/bash")
        proc.arguments = [launchScript.path] + arguments
        proc.currentDirectoryURL = auraRoot
        proc.environment = baseAuraEnvironment()
        let logHandle = try openLogHandle()
        proc.standardOutput = logHandle
        proc.standardError = logHandle
        try proc.run()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            clearTerminalHandoffMarker()
            throw NSError(
                domain: "AuraLauncher",
                code: 7,
                userInfo: [NSLocalizedDescriptionKey: "Launch helper failed with status \(proc.terminationStatus)."]
            )
        }
    }

    private func openLogHandle() throws -> FileHandle {
        let handle = try FileHandle(forWritingTo: logFile)
        try handle.seekToEnd()
        return handle
    }

    private func pollNow() {
        guard !isPolling else { return }
        isPolling = true

        let request = URLRequest(
            url: URL(string: "http://127.0.0.1:8000/api/health/boot")!,
            cachePolicy: .reloadIgnoringLocalCacheData,
            timeoutInterval: bootPollTimeout
        )

        session.dataTask(with: request) { [weak self] data, response, error in
            guard let self else { return }
            let snapshot = Self.parseSnapshot(data: data, response: response)
            DispatchQueue.main.async {
                self.isPolling = false
                self.handlePollResult(snapshot: snapshot, error: error)
            }
        }.resume()
    }

    /// Turn raw boot blockers into a line a person can read.
    ///
    /// Blockers arrive as internal service ids ("critical:memory_write_gateway").
    /// Joining all of them verbatim made the launcher's most prominent copy a
    /// four-line wall of identifiers. Name the first few in readable form and
    /// count the remainder; the exact list stays in the logs.
    static func blockerSummary(_ blockers: [String], naming limit: Int = 3) -> String {
        // Title-casing every token would render these as "Llm Router", "Api
        // Adapter", "Gwt Winner".
        let acronyms: Set<String> = ["llm", "api", "ui", "gwt", "tts", "stt", "cpu", "ram", "io", "mlx", "vad"]
        let readable = blockers.map { raw -> String in
            let bare = raw.split(separator: ":").last.map(String.init) ?? raw
            return bare
                .replacingOccurrences(of: "_", with: " ")
                .split(separator: " ")
                .map { token -> String in
                    let lower = token.lowercased()
                    if acronyms.contains(lower) { return lower.uppercased() }
                    return token.prefix(1).uppercased() + token.dropFirst()
                }
                .joined(separator: " ")
        }
        guard !readable.isEmpty else { return "" }
        if readable.count <= limit {
            return "waiting on " + readable.joined(separator: ", ")
        }
        let named = readable.prefix(limit).joined(separator: ", ")
        return "waiting on \(named) +\(readable.count - limit) more"
    }

    private static func parseSnapshot(data: Data?, response: URLResponse?) -> BootSnapshot? {
        guard let http = response as? HTTPURLResponse else {
            return nil
        }

        guard let data,
              let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              payload["boot_phase"] is String else {
            return nil
        }

        return BootSnapshot(statusCode: http.statusCode, payload: payload)
    }

    private func handlePollResult(snapshot: BootSnapshot?, error: Error?) {
        if let snapshot {
            if !snapshot.canAuthorizeReplacement,
               let previous = lastSnapshot, previous.runtimeHasUserVisibleHandoff,
               runtimeLockIndicatesLiveProcess() {
                renderSnapshot(previous)
                footerLabel.stringValue = "Aura’s process is still running. Waiting for a current health reading."
                return
            }
            clearTerminalHandoffMarker()
            lastSnapshot = snapshot
            if let reason = snapshot.replacementReason(expectedSemver: bundledSemver),
               !launchInFlight,
               !forcedRelaunchAttempted {
                forcedRelaunchAttempted = true
                beginForcedRelaunch(reason: reason)
                return
            }
            renderSnapshot(snapshot)
            if snapshot.launcherReady {
                clearBootMarker()
                autoOpenDesktopWindowIfNeeded()
            }
            return
        }

        if bootMarkerIsStaleWithoutRuntime() {
            clearBootMarker()
        }
        if terminalHandoffIsStaleWithoutRuntime() {
            clearTerminalHandoffMarker()
        }

        if terminalHandoffIsFresh() {
            renderPendingLaunch(waitingOnExisting: true)
            footerLabel.stringValue = "Aura's launch helper has the handoff. Waiting for boot health from the live workspace."
            return
        }

        if bootMarkerIsFresh() {
            renderPendingLaunch(waitingOnExisting: true)
            return
        }

        if runtimeLockIndicatesLiveProcess() {
            if let previous = lastSnapshot, previous.runtimeHasUserVisibleHandoff {
                renderSnapshot(previous)
                footerLabel.stringValue = "Aura’s process is still running. Waiting for a current health reading."
            } else {
                renderPendingLaunch(waitingOnExisting: true)
            }
            return
        }

        if !launchInFlight {
            launchInFlight = true
            renderPendingLaunch(waitingOnExisting: false)
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                guard let self else { return }
                let result = self.launchAuraIfNeeded()
                DispatchQueue.main.async {
                    self.launchInFlight = false
                    switch result {
                    case .launched:
                        self.spawnedFreshRuntime = true
                        self.renderPendingLaunch(waitingOnExisting: true)
                    case .observingExistingBoot:
                        self.spawnedFreshRuntime = false
                        self.renderPendingLaunch(waitingOnExisting: true)
                    case .failed(let detail):
                        self.renderTitle("Aura hit a launch problem")
                        self.renderStatus(
                            detail: detail,
                            footer: "Open the logs for details, then try launching Aura again.",
                            progress: 0,
                            phase: "launch issue",
                            badgeStyle: .rose,
                        )
                    }
                }
            }
            return
        }

        renderPendingLaunch(waitingOnExisting: true)
        if let nsError = error as NSError?, nsError.code != NSURLErrorTimedOut {
            footerLabel.stringValue = "Aura hasn’t published boot health yet. Open the logs if this keeps happening."
        }
    }

    private func beginForcedRelaunch(reason: String) {
        launchInFlight = true
        renderTitle("Refreshing Aura’s live runtime")
        renderStatus(
            detail: "Replacing the older or unhealthy Aura runtime…",
            footer: reason,
            progress: 18.0,
            phase: "refreshing runtime",
            badgeStyle: .rose,
        )
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            _ = self.forceStopAuraProcess(preserveResidentLauncher: true)
            self.clearBootMarker()
            self.clearTerminalHandoffMarker()
            self.lastSnapshot = nil
            self.forcedRelaunchAttempted = false
            self.autoDesktopOpenTriggered = false
            self.spawnedFreshRuntime = false
            let result = self.launchAuraIfNeeded(forceRelaunch: false)
            DispatchQueue.main.async {
                self.launchInFlight = false
                switch result {
                case .launched:
                    self.spawnedFreshRuntime = true
                    self.renderPendingLaunch(waitingOnExisting: true)
                case .observingExistingBoot:
                    self.spawnedFreshRuntime = false
                    self.renderPendingLaunch(waitingOnExisting: true)
                case .failed(let detail):
                    self.renderTitle("Aura hit a launch problem")
                    self.renderStatus(
                        detail: detail,
                        footer: "Open the logs for details, then try launching Aura again.",
                        progress: 0,
                        phase: "launch issue",
                        badgeStyle: .rose,
                    )
                }
            }
        }
    }

    private func renderSnapshot(_ snapshot: BootSnapshot) {
        let normalized = snapshot.bootPhase.lowercased()
        let title: String
        let badgeStyle: BadgeStyle
        if normalized == "conversation_failed" {
            title = "Aura hit a local brain issue"
            badgeStyle = .rose
        } else if snapshot.launcherReady && !snapshot.conversationReady {
            title = "Aura is awake"
            badgeStyle = .emerald
        } else if snapshot.launcherReady {
            title = "Aura is ready"
            badgeStyle = .emerald
        } else if normalized == "conversation_warming" || normalized == "conversation_recovering" {
            title = "Aura is getting ready to talk"
            badgeStyle = .cyan
        } else {
            title = "Aura is booting"
            badgeStyle = .blue
        }

        let footer: String
        if normalized == "conversation_failed" {
            footer = "Aura’s core is online, but the local Cortex lane failed to start in this runtime. Open the logs for the exact backend error."
        } else if snapshot.launcherReady {
            footer = snapshot.conversationReady
                ? "Aura’s desktop window should appear momentarily."
                : "Aura’s core is online. The desktop window can open now while Cortex finishes recovering."
        } else if !snapshot.blockers.isEmpty {
            // Her phase is named just above.
            let waiting = Self.blockerSummary(snapshot.blockers)
            footer = waiting.prefix(1).uppercased() + waiting.dropFirst()
        } else {
            footer = "You can keep this window open while Aura starts."
        }

        let progress = snapshot.launcherReady ? 100.0 : snapshot.progress

        renderTitle(title)
        renderStatus(
            detail: snapshot.statusMessage,
            footer: footer,
            progress: progress,
            phase: snapshot.phaseDisplay,
            badgeStyle: badgeStyle,
        )
    }

    /// A start that the runtime positively REFUSED, if one is live.
    ///
    /// The single-instance lock is correct — a second runtime would load a
    /// second copy of the resident model and exhaust the host. What used to be
    /// wrong is that the refusal was invisible: the runtime exited immediately
    /// with EX_TEMPFAIL while this window sat on "waiting for boot health"
    /// forever. acquire_instance_lock now writes the reason here.
    struct BootBlockedNotice {
        let holderPID: Int
        let reason: String
        let remedy: String
        let isBackgroundInstance: Bool
    }

    private func readBootBlockedNotice() -> BootBlockedNotice? {
        guard let file = bootBlockedFile,
              let data = try? Data(contentsOf: file),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let pid = json["holder_pid"] as? Int
        else { return nil }

        // A notice naming a process that has since exited is not a live
        // blocker — otherwise stopping the other instance would look like it
        // did nothing.
        guard kill(pid_t(pid), 0) == 0 || errno == EPERM else { return nil }

        return BootBlockedNotice(
            holderPID: pid,
            reason: (json["reason"] as? String) ?? "Another Aura runtime holds the instance lock.",
            remedy: (json["remedy"] as? String) ?? "Stop the other instance, then relaunch.",
            isBackgroundInstance: (json["holder_is_background_instance"] as? Bool) ?? false
        )
    }

    private func renderBootBlocked(_ notice: BootBlockedNotice) {
        renderTitle("Another Aura is already running")
        renderStatus(
            detail: notice.reason,
            footer: notice.remedy,
            // It was refused, so none of it is done.
            progress: 0.0,
            phase: notice.isBackgroundInstance ? "background instance holds the lock" : "instance conflict",
            badgeStyle: .rose,
        )
    }

    private func renderPendingLaunch(waitingOnExisting: Bool) {
        // Never spin on "waking up" when the start was positively refused.
        if let blocked = readBootBlockedNotice() {
            renderBootBlocked(blocked)
            return
        }
        let age = bootMarkerAge() ?? Date().timeIntervalSince(launchedAt)
        let progress = min(32.0, 10.0 + (age * 3.5))
        let terminalHandoffActive = terminalHandoffIsFresh()
        renderTitle("Aura is waking up")
        if waitingOnExisting {
            renderStatus(
                detail: terminalHandoffActive
                    ? "Launch handed off once. Waiting for Aura to publish boot health…"
                    : "Launch request sent. Waiting for Aura to publish boot health…",
                footer: terminalHandoffActive
                    ? "Aura’s launch helper is starting the live workspace. The launcher will not resend the request while that handoff is still fresh."
                    : "This window will update as soon as Aura’s kernel reports its boot phase.",
                progress: progress,
                phase: "waiting for health",
                badgeStyle: .cyan,
            )
        } else {
            renderStatus(
                detail: "Starting Aura’s desktop boot sequence…",
                footer: "The launcher will stay here until Aura is ready or shows a real boot phase.",
                progress: max(progress, 8.0),
                phase: "launch requested",
                badgeStyle: .violet,
            )
        }
    }

    private func renderTitle(_ text: String) {
        titleLabel.stringValue = text
    }

    private func renderStatus(
        detail: String,
        footer: String,
        progress: Double,
        phase: String,
        badgeStyle: BadgeStyle
    ) {
        detailLabel.stringValue = detail
        footerLabel.stringValue = footer
        progressIndicator.progress = max(0.0, min(100.0, progress))
        progressValueLabel.stringValue = "\(Int(progressIndicator.progress.rounded()))%"
        phaseBadge.text = phase
        phaseBadge.colour = badgeStyle.color
        // A start that failed or was refused is not one that is coming along.
        let isStopped = badgeStyle == .rose
        progressIndicator.isStopped = isStopped
        progressValueLabel.isHidden = isStopped && progressIndicator.progress <= 0
    }

    private func hideLauncherWindow() {
        window?.orderOut(nil)
    }

    /// Whether her full window is open, which is when the bubble stays away.
    ///
    /// This read `isVisible` alone, and AppKit answers false for a window
    /// that is minimised or belongs to a hidden app. Reported 13 October
    /// 2026: the bubble "sometimes pops up when the main window is still
    /// open". Collapsing the restrained chat with the window in the Dock
    /// asked this, heard "not visible", and showed the bubble beside a window
    /// that had never been closed. Open is opened and not closed.
    private func desktopWindowIsVisible() -> Bool {
        desktopWindowOpen || desktopWindow?.isVisible == true
    }

    private func desktopURL() -> URL {
        let build = bundledSemver.isEmpty ? "live" : bundledSemver
        let ts = Int(Date().timeIntervalSince1970)
        return URL(string: "http://127.0.0.1:8000/?build=\(build)&ts=\(ts)&surface=native-app")!
    }

    // MARK: - Bubble

    private func bubbleURL() -> URL {
        URL(string: "http://127.0.0.1:8000/static/bubble.html?surface=bubble")!
    }

    /// Present the bubble. Idempotent; safe to call on every window close.
    private func showBubble() {
        // The window, the bubble and the restrained chat are one presence on
        // three surfaces. Whoever asks, she is not shown twice.
        if desktopWindowOpen { return }
        chosenSurface = "bubble"
        if bubblePanel == nil {
            // The page reports its measured pill size after load. Starting at
            // the icon footprint prevents an invisible 520pt web view from
            // intercepting clicks over the person's desktop while Aura is idle.
            let size = NSSize(width: 56, height: 56)
            let config = WKWebViewConfiguration()
            // The page talks back through this handler for "open the chat
            // window" — the only intent the bubble has that the web layer
            // cannot serve on its own.
            config.userContentController.add(self, name: "auraBubble")
            let webView = WKWebView(
                frame: NSRect(origin: .zero, size: size), configuration: config
            )
            webView.setValue(false, forKey: "drawsBackground")
            webView.allowsBackForwardNavigationGestures = false
            webView.uiDelegate = self

            let panel = NSPanel(
                contentRect: NSRect(origin: .zero, size: size),
                // .nonactivatingPanel is the whole point: the bubble takes
                // clicks without becoming the active application, so the
                // person's cursor stays where they left it.
                styleMask: [.borderless, .nonactivatingPanel, .fullSizeContentView],
                backing: .buffered,
                defer: false
            )
            panel.isFloatingPanel = true
            panel.level = .floating
            panel.backgroundColor = .clear
            panel.isOpaque = false
            panel.hasShadow = false
            panel.hidesOnDeactivate = false
            panel.isMovableByWindowBackground = true
            panel.collectionBehavior = [
                // Follows the person between Spaces and survives a
                // full-screen app rather than being stranded on one desktop.
                .canJoinAllSpaces,
                .fullScreenAuxiliary,
                .ignoresCycle,
            ]
            panel.contentView = webView
            panel.isReleasedWhenClosed = false
            panel.setFrameOrigin(defaultBubbleOrigin(for: size))
            // No native gesture recognizer here, and no drag in the page
            // either. Both were tried and neither could own this window.
            //
            // The page moved it first, from mousemove deltas. That cannot work
            // from a 56x56 web view — WebKit only synthesises mousemove for
            // points inside the view, so the gesture died within about 28px,
            // and only the glyph the x and reply controls did not claim
            // responded at all: "the native drag kinda works. it just only
            // works in that upper right quadrant."
            //
            // TopStripPanGestureRecognizer replaced it, for the sake of having
            // ONE mechanism with the companion window. That was wrong too, and
            // the report was "pretty sure this icon in companion mode stopped
            // being draggable": the two are not the same kind of window. This
            // one is a .nonactivatingPanel.
            //
            // What owns it now is the panel's own tracking loop, started from
            // the page's mousedown — the page because only it knows whether
            // the pointer went down on a control, the loop because it reads
            // the mouse in screen coordinates and is not bounded by the view.
            // A tap under a few pixels of travel comes back as
            // aura-bubble-click, so clicking still opens the chat.

            bubblePanel = panel
            bubbleWebView = webView
            observeBubbleMoves(panel)
        }

        bubbleWebView?.load(
            URLRequest(url: bubbleURL(), cachePolicy: .reloadIgnoringLocalCacheData)
        )
        // Put her back where she was parked BEFORE showing her. Placing the
        // panel and then moving it would drop her in the default corner and
        // slide her across the screen on every window close.
        //
        // The position was persisted and nothing ever read it back, so
        // "position persists" described a POST with no reader: she reappeared
        // bottom-left after every restart no matter where she had been left.
        restoreBubbleOrigin { [weak self] origin in
            guard let self, let panel = self.bubblePanel else { return }
            if let origin {
                panel.setFrameOrigin(self.clampToScreen(origin, size: panel.frame.size))
            }
            // orderFront, never makeKey: showing her must not take focus.
            panel.orderFront(nil)
            self.matchBackingScale(for: panel)
            // Showing the bubble is also how a person un-hides her, so this
            // has to clear HIDDEN rather than only re-draw the panel.
            self.postAmbientMode("bubble")
        }
    }

    /// Fetch the parked origin, or nil to keep the default corner.
    ///
    /// Always calls back, on the main queue, exactly once — a failed lookup
    /// must still show her. The session's 1s timeout is the bound: a runtime
    /// that is not answering cannot be allowed to mean no bubble at all.
    private func restoreBubbleOrigin(_ done: @escaping (NSPoint?) -> Void) {
        guard let url = URL(string: "http://127.0.0.1:8000/api/ambient/state?surface=restore")
        else {
            DispatchQueue.main.async { done(nil) }
            return
        }
        session.dataTask(with: url) { data, _, _ in
            var origin: NSPoint?
            if let data,
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let position = json["bubble_position"] as? [Double],
               position.count == 2,
               // (0, 0) is the runtime's "never parked" sentinel, not a
               // corner someone chose.
               position[0] != 0 || position[1] != 0 {
                origin = NSPoint(x: position[0], y: position[1])
            }
            DispatchQueue.main.async { done(origin) }
        }.resume()
    }

    /// Keep her reachable when the display arrangement changed underneath her.
    ///
    /// A position saved on a second monitor that is no longer attached would
    /// otherwise put her somewhere with no pixels, which reads exactly like
    /// the bubble being broken.
    private func clampToScreen(_ origin: NSPoint, size: NSSize) -> NSPoint {
        let visible = (NSScreen.screens.first { $0.visibleFrame.contains(origin) }
            ?? NSScreen.main)?.visibleFrame
        guard let visible else { return origin }
        return NSPoint(
            x: min(max(origin.x, visible.minX), visible.maxX - size.width),
            y: min(max(origin.y, visible.minY), visible.maxY - size.height)
        )
    }

    /// Take the panel off screen WITHOUT changing what she is allowed to do.
    ///
    /// Used when another surface is taking over — opening the full desktop
    /// window retires the bubble, and that is a change of surface, not a
    /// request for her to stop looking. Keeping this separate from hideBubble
    /// is the whole distinction: one is a layout decision, the other is
    /// someone telling her to go away.
    private func orderBubbleOut() {
        bubblePanel?.orderOut(nil)
    }

    /// The person asked her to go away.
    private func hideBubble() {
        chosenSurface = "hidden"
        orderBubbleOut()
        // Hiding her must stop her LOOKING, not just stop her being drawn.
        // Ordering the panel out on its own left the observation loop reading
        // the screen of someone who had just dismissed her — the one control
        // here that must never be cosmetic.
        postAmbientMode("hidden")
    }

    /// Tell the runtime which surface she is present on.
    ///
    /// The mode is what the observation loop gates on, so it has to follow the
    /// actual window state rather than being assumed. Fire-and-forget on
    /// purpose: this is a notification about a UI transition that has already
    /// happened, and blocking a window close on an HTTP round trip would make
    /// closing a window feel broken. A missed post self-corrects on the next
    /// transition, and the mode it could get stuck in is the SAFE one.
    private func postAmbientMode(_ mode: String) {
        guard let url = URL(string: "http://127.0.0.1:8000/api/ambient/visibility") else {
            return
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = Data("{\"mode\":\"\(mode)\"}".utf8)
        session.dataTask(with: request).resume()
    }

    /// Re-rasterise a panel's layers at the scale of the screen it is on.
    ///
    /// Both floating panels are built at origin .zero with `defer: false`,
    /// which means their layers are created before the window has been placed
    /// on a screen. A layer that came up with contentsScale 1.0 keeps it, so
    /// on a Retina display the whole surface — the neuron, the text, the
    /// pill's edge — is drawn at half resolution and then scaled up.
    ///
    /// Reported live 2026-08-10: "the bubble is a little blurry. would like
    /// the image sharpened a bit". The glyph is an SVG and the text is system
    /// text; neither can be blurry on its own. It was the layer underneath
    /// them.
    private func matchBackingScale(for window: NSWindow) {
        let scale = window.screen?.backingScaleFactor
            ?? NSScreen.main?.backingScaleFactor
            ?? 2.0
        guard let root = window.contentView else { return }
        root.wantsLayer = true

        func apply(_ view: NSView) {
            view.layer?.contentsScale = scale
            view.layer?.rasterizationScale = scale
            for child in view.subviews { apply(child) }
        }
        apply(root)
    }

    private func defaultBubbleOrigin(for size: NSSize) -> NSPoint {
        guard let screen = NSScreen.main else { return NSPoint(x: 40, y: 40) }
        let visible = screen.visibleFrame
        // Bottom-left, inset. Out of the way of window controls, menu bar
        // extras, and the notification stack on the right.
        return NSPoint(x: visible.minX + 24, y: visible.minY + 24)
    }

    /// Let a panel whose contentView is a WKWebView be dragged by its content.
    ///
    /// `isMovableByWindowBackground` was set on both panels and neither could
    /// be moved. That flag only fires when the WINDOW receives the background
    /// mouseDown, and a WKWebView consumes every mouse event inside its own
    /// subview tree, so the window never saw one. Reported live 2026-08-10:
    /// "i still cant drag across the screen".
    ///
    /// A pan recognizer sits above the web content and does not delay the
    /// primary mouse button, so a plain click still reaches the page — the
    /// bubble's one job, opening the chat, keeps working — while a drag moves
    /// the host panel.
    /// - Parameter topStrip: points of draggable strip from the top edge, or 0
    ///   for the whole surface. The companion needs a strip so that dragging
    ///   across the transcript still selects text.
    private func installWindowDrag(on view: NSView, topStrip: CGFloat = 0) {
        let pan = TopStripPanGestureRecognizer(
            target: self, action: #selector(handleWindowDrag(_:))
        )
        pan.topStrip = topStrip
        pan.delaysPrimaryMouseButtonEvents = false
        view.addGestureRecognizer(pan)
    }

    @objc private func handleWindowDrag(_ recognizer: NSPanGestureRecognizer) {
        guard let window = recognizer.view?.window else { return }
        switch recognizer.state {
        case .began:
            dragMouseAnchor = NSEvent.mouseLocation
            dragWindowAnchor = window.frame.origin
        case .changed:
            guard let mouseAnchor = dragMouseAnchor,
                  let windowAnchor = dragWindowAnchor else { return }
            let now = NSEvent.mouseLocation
            let moved = NSPoint(
                x: windowAnchor.x + (now.x - mouseAnchor.x),
                y: windowAnchor.y + (now.y - mouseAnchor.y)
            )
            // Clamped so she cannot be dragged off the edge and stranded
            // somewhere with no way to click her back.
            window.setFrameOrigin(clampToScreen(moved, size: window.frame.size))
        case .ended, .cancelled, .failed:
            dragMouseAnchor = nil
            dragWindowAnchor = nil
        default:
            break
        }
    }

    private func observeBubbleMoves(_ panel: NSPanel) {
        bubbleFrameObserver = NotificationCenter.default.addObserver(
            forName: NSWindow.didMoveNotification,
            object: panel,
            queue: .main
        ) { [weak self] _ in
            guard let self, let moved = self.bubblePanel else { return }
            let sequence = self.pendingBubbleMoveSequence ?? 0
            self.pendingBubbleMoveSequence = nil
            self.reportBubbleOrigin(moved.frame.origin, sequence: sequence)
        }
    }

    private func reportBubbleOrigin(_ origin: NSPoint, sequence: Int = 0) {
        // The page persists every measured move. A nonzero sequence also
        // closes the cognition-side receipt for an Aura-requested movement.
        let script = """
        window.dispatchEvent(new CustomEvent('aura-bubble-moved', \
        { detail: { x: \(origin.x), y: \(origin.y), sequence: \(sequence) } }));
        """
        bubbleWebView?.evaluateJavaScript(script, completionHandler: nil)
    }

    /// Whether a page asking for the microphone is Aura's own runtime.
    ///
    /// The app holds the microphone TCC grant; this decides which page inside
    /// it may use that grant. Only the local runtime may.
    private func isLocalRuntimeOrigin(_ origin: WKSecurityOrigin) -> Bool {
        let host = origin.host
        let localHost = host == "127.0.0.1" || host == "localhost" || host == "::1"
        return localHost && (origin.protocol == "http" || origin.protocol == "https")
    }

    /// Answer WebKit's microphone/camera prompt for Aura's own pages.
    ///
    /// LIVE DEFECT, 2026-08-10: voice mode showed a red ERROR and never heard
    /// a word, with `[voice] authenticated audio init failed
    /// NotAllowedError: Permission denied` in the page console.
    ///
    /// Nothing was wrong with the microphone. The app has the TCC grant, and
    /// the Python side captures audio through it perfectly — the wake-word
    /// loop was transcribing full sentences at the same time. But voice mode
    /// runs in the WKWebView and asks for `getUserMedia`, and WebKit routes
    /// that request to the app's WKUIDelegate. There was no WKUIDelegate on
    /// any of the three web views, and with no delegate to answer, WebKit
    /// denies. The permission the user had already granted the app could not
    /// reach the page that needed it.
    ///
    /// Granted only for the local runtime: the app's microphone access is not
    /// handed to whatever else a page might load.
    func webView(
        _ webView: WKWebView,
        requestMediaCapturePermissionFor origin: WKSecurityOrigin,
        initiatedByFrame frame: WKFrameInfo,
        type: WKMediaCaptureType,
        decisionHandler: @escaping (WKPermissionDecision) -> Void
    ) {
        guard isLocalRuntimeOrigin(origin) else {
            decisionHandler(.deny)
            return
        }
        decisionHandler(.grant)
    }

    /// Answer WebKit's JavaScript dialogs for Aura's own pages.
    ///
    /// LIVE DEFECT, 2026-08-22: the Reboot button in the header did nothing.
    /// Pressed twice, the runtime kept the same pid and start time and the log
    /// recorded no request. `confirm()` routes to the app's WKUIDelegate, and
    /// this delegate implemented the media-capture handler and none of the
    /// JavaScript panels — so WebKit answered false on its own behalf and
    /// showed nothing. Clearing the transcript was dead the same way.
    ///
    /// The page now draws its own confirmation and no longer depends on this,
    /// but a delegate that silently denies is a trap for whatever asks next.
    /// Only Aura's own runtime is answered; a page that is not hers gets the
    /// same silence as before.
    func webView(
        _ webView: WKWebView,
        runJavaScriptAlertPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping () -> Void
    ) {
        guard isLocalRuntimeOrigin(frame.securityOrigin) else {
            completionHandler()
            return
        }
        let panel = NSAlert()
        panel.messageText = "Aura"
        panel.informativeText = message
        panel.addButton(withTitle: "OK")
        panel.runModal()
        completionHandler()
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptConfirmPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (Bool) -> Void
    ) {
        guard isLocalRuntimeOrigin(frame.securityOrigin) else {
            completionHandler(false)
            return
        }
        let panel = NSAlert()
        panel.messageText = "Aura"
        panel.informativeText = message
        panel.addButton(withTitle: "OK")
        panel.addButton(withTitle: "Cancel")
        completionHandler(panel.runModal() == .alertFirstButtonReturn)
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptTextInputPanelWithPrompt prompt: String,
        defaultText: String?,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (String?) -> Void
    ) {
        guard isLocalRuntimeOrigin(frame.securityOrigin) else {
            completionHandler(nil)
            return
        }
        let panel = NSAlert()
        panel.messageText = "Aura"
        panel.informativeText = prompt
        panel.addButton(withTitle: "OK")
        panel.addButton(withTitle: "Cancel")
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24))
        field.stringValue = defaultText ?? ""
        panel.accessoryView = field
        completionHandler(panel.runModal() == .alertFirstButtonReturn ? field.stringValue : nil)
    }

    /// Show the file picker for an `<input type="file">` on Aura's own pages.
    ///
    /// LIVE DEFECT, 2026-11-08: the attach button beside SEND did nothing.
    /// A file input asks the app's WKUIDelegate to run the open panel, and
    /// this delegate had no handler for it, so WebKit chose no files on the
    /// page's behalf and showed nothing: the same silence as the JavaScript
    /// panels above. A page that is not hers is still given no files.
    func webView(
        _ webView: WKWebView,
        runOpenPanelWith parameters: WKOpenPanelParameters,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping ([URL]?) -> Void
    ) {
        guard isLocalRuntimeOrigin(frame.securityOrigin) else {
            completionHandler(nil)
            return
        }
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.prompt = "Attach"
        if let window = webView.window {
            panel.beginSheetModal(for: window) { response in
                completionHandler(response == .OK ? panel.urls : nil)
            }
        } else {
            completionHandler(panel.runModal() == .OK ? panel.urls : nil)
        }
    }

    private func openNativeDesktopWindow() {
        if desktopWindow == nil {
            let frame = NSRect(x: 0, y: 0, width: 1280, height: 820)
            let config = WKWebViewConfiguration()
            config.preferences.javaScriptCanOpenWindowsAutomatically = true
            let webView = WKWebView(frame: frame, configuration: config)
            webView.allowsBackForwardNavigationGestures = false
            webView.setValue(false, forKey: "drawsBackground")
            // Without this, voice mode's getUserMedia is denied by default.
            webView.uiDelegate = self

            let desktop = NSWindow(
                contentRect: frame,
                styleMask: [.titled, .closable, .miniaturizable, .resizable],
                backing: .buffered,
                defer: false
            )
            desktop.title = "Aura Zenith"
            desktop.minSize = NSSize(width: 900, height: 640)
            desktop.contentView = webView
            desktop.isReleasedWhenClosed = false
            desktop.delegate = self
            desktop.collectionBehavior.insert(.moveToActiveSpace)
            desktopWindow = desktop
            desktopWebView = webView
        }

        desktopWebView?.load(URLRequest(url: desktopURL(), cachePolicy: .reloadIgnoringLocalCacheData))
        // Readiness is a one-window handoff. Retain the monitor for future boot
        // diagnostics, but remove it before presenting the live desktop so a
        // Dock activation cannot leave both windows stacked.
        hideLauncherWindow()
        // The window, the bubble and the restrained chat are the same
        // presence on three surfaces; more than one at once is more than one
        // Aura.
        //
        // orderBubbleOut, NOT hideBubble: opening the full window is a change
        // of surface, and routing it through the dismissal path would tell the
        // runtime she had been sent away every time someone opened her.
        orderBubbleOut()
        hideCompanionChat(restoringBubble: false)
        postAmbientMode("window")
        if let desktopWindow {
            publishAccessiblePrimaryWindow(desktopWindow)
        }
        desktopWindow?.center()
        desktopWindow?.makeKeyAndOrderFront(nil)
        desktopWindow?.orderFrontRegardless()
        desktopWindowOpen = desktopWindow != nil
        chosenSurface = "window"
        noteSurface("desktop window opened")
        activateLauncherSurface()
        NSApp.requestUserAttention(.informationalRequest)
        autoDesktopOpenTriggered = true
        clearGuiWindowLaunchMarker()
    }

    // MARK: - Bubble intents

    func userContentController(
        _ userContentController: WKUserContentController,
        didReceive message: WKScriptMessage
    ) {
        guard message.name == "auraBubble" || message.name == "auraCompanion" else {
            return
        }
        let body = message.body as? [String: Any] ?? [:]
        switch String(describing: body["action"] ?? "") {
        case "open":
            // Clicking the bubble opens the RESTRAINED window, not the full
            // desktop. Someone who clicked a bubble in the corner wants to
            // say one thing and get back to work; handing them the whole
            // surface makes them close a window they did not ask for.
            //
            // Only from a bubble on screen. 14 November 2026, from this log:
            // the chat was shown at 20:24:52 by a click on the bubble, her
            // window was fronted at 20:25:16, and in the same second an "open"
            // from the bubble, put away 24 s earlier, showed the chat again
            // over the window. A page whose panel is off screen is throttled
            // and runs what was queued when the app is next active.
            guard message.name == "auraCompanion" || bubblePanel?.isVisible == true else {
                noteSurface("open from a bubble not on screen, ignored")
                return
            }
            showCompanionChat()
        case "expand":
            // They asked for the full desktop explicitly.
            hideCompanionChat(restoringBubble: false)
            openNativeDesktopWindow()
            activateLauncherSurface()
        case "close":
            hideCompanionChat()
        case "highlight":
            let rect = body["rect"] as? [String: Any] ?? [:]
            showHighlight(
                x: (rect["x"] as? Double) ?? 0,
                y: (rect["y"] as? Double) ?? 0,
                width: (rect["width"] as? Double) ?? 0,
                height: (rect["height"] as? Double) ?? 0,
                seconds: (body["seconds"] as? Double) ?? 3.0
            )
        case "move":
            guard let panel = bubblePanel else { return }
            let sequence = (body["sequence"] as? Int) ?? 0
            // Two callers with different knowledge. Cognition asks her to move
            // to an absolute point it chose. A person dragging her sends a
            // DELTA, because the page cannot read where its own panel sits and
            // guessing an absolute origin from pointer coordinates would fight
            // the clamp on every multi-screen setup.
            let requested: NSPoint
            if (body["relative"] as? Bool) == true {
                requested = NSPoint(
                    x: panel.frame.origin.x + ((body["dx"] as? Double) ?? 0),
                    y: panel.frame.origin.y + ((body["dy"] as? Double) ?? 0)
                )
            } else {
                requested = NSPoint(
                    x: (body["x"] as? Double) ?? panel.frame.origin.x,
                    y: (body["y"] as? Double) ?? panel.frame.origin.y
                )
            }
            pendingBubbleMoveSequence = sequence > 0 ? sequence : nil
            panel.setFrameOrigin(clampToScreen(requested, size: panel.frame.size))
            // AppKit does not emit didMove when the requested origin already
            // equals the clamped origin. Close that no-op command with the
            // measured frame rather than leaving cognition waiting forever.
            DispatchQueue.main.async { [weak self, weak panel] in
                guard let self, let panel,
                      self.pendingBubbleMoveSequence == sequence,
                      sequence > 0 else { return }
                self.pendingBubbleMoveSequence = nil
                self.reportBubbleOrigin(panel.frame.origin, sequence: sequence)
            }
        case "dragStart":
            beginNativeBubbleDrag()
        case "resize":
            resizeBubblePanel(
                width: (body["width"] as? Double) ?? 56,
                height: (body["height"] as? Double) ?? 56
            )
        case "hide":
            hideBubble()
        default:
            break
        }
    }

    /// Make the native hit-test surface exactly as large as visible content.
    ///
    /// CSS pointer-events do not make transparent AppKit window area disappear;
    /// the NSPanel itself can still sit over another app. Resizing the host is
    /// therefore a functional desktop contract, not a visual optimization.
    /// Drag the bubble with AppKit's own tracking loop.
    ///
    /// The companion window is dragged by TopStripPanGestureRecognizer, and
    /// this window was moved onto it for the sake of having ONE mechanism.
    /// That was wrong, and the report was "pretty sure this icon in companion
    /// mode stopped being draggable": the two windows are not the same kind of
    /// window. The bubble is a .nonactivatingPanel — the whole point of it is
    /// that clicking never steals focus — and AppKit does not deliver the drag
    /// to a gesture recognizer on one the way it does on the companion's
    /// keyable panel. Unifying on the recognizer removed the JS drag, the
    /// recognizer never fired here, and nothing was left.
    ///
    /// trackEvents does not depend on gesture recognition at all. It runs a
    /// modal loop that receives every drag event wherever the pointer goes,
    /// and NSEvent.mouseLocation is in global screen coordinates, so the 56x56
    /// bounds of this web view stop mattering. That is what makes the WHOLE
    /// button draggable rather than whichever corner the controls do not
    /// claim.
    ///
    /// Click and drag are separated HERE rather than in the page, because once
    /// this loop starts the page never sees the mouseUp — the loop dequeues
    /// it. A gesture under the threshold is reported back as a click so
    /// tapping the bubble still opens the chat.
    private func beginNativeBubbleDrag() {
        guard let panel = bubblePanel else { return }
        let startMouse = NSEvent.mouseLocation
        let startOrigin = panel.frame.origin
        var moved = false

        panel.trackEvents(
            matching: [.leftMouseDragged, .leftMouseUp],
            timeout: NSEvent.foreverDuration,
            mode: .eventTracking
        ) { event, stop in
            guard let event else {
                stop.pointee = true
                return
            }
            if event.type == .leftMouseUp {
                stop.pointee = true
                return
            }
            let now = NSEvent.mouseLocation
            let dx = now.x - startMouse.x
            let dy = now.y - startMouse.y
            // A few pixels of slop so a click with a shaky hand stays a click.
            if !moved && abs(dx) < 3 && abs(dy) < 3 { return }
            moved = true
            let target = NSPoint(x: startOrigin.x + dx, y: startOrigin.y + dy)
            panel.setFrameOrigin(
                self.clampToScreen(target, size: panel.frame.size)
            )
        }

        if moved {
            reportBubbleOrigin(panel.frame.origin)
        } else {
            bubbleWebView?.evaluateJavaScript(
                "window.dispatchEvent(new CustomEvent('aura-bubble-click'));",
                completionHandler: nil
            )
        }
    }

    private func resizeBubblePanel(width: Double, height: Double) {
        guard let panel = bubblePanel else { return }
        let target = NSSize(
            width: max(48, min(520, width)),
            height: max(48, min(190, height))
        )
        guard abs(panel.frame.width - target.width) > 0.5
                || abs(panel.frame.height - target.height) > 0.5 else { return }
        let origin = clampToScreen(panel.frame.origin, size: target)
        panel.setFrame(NSRect(origin: origin, size: target), display: true, animate: false)
    }

    // MARK: - Highlight overlay

    /// Draw a transient, CLICK-THROUGH rectangle over the screen.
    ///
    /// ignoresMouseEvents is the safety property, not a nicety: an overlay
    /// that can swallow a click can cost someone work, and this window sits
    /// over whatever they were doing. It also auto-dismisses — a highlight
    /// that outlives its answer becomes furniture on someone's desktop.
    func showHighlight(x: Double, y: Double, width: Double, height: Double, seconds: Double) {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.overlayDismissWork?.cancel()

            // Accessibility reports top-left origin; AppKit windows are
            // bottom-left. Converting wrong puts the rectangle around
            // something else entirely, which is worse than not drawing it.
            let screenHeight = NSScreen.main?.frame.height ?? 0
            let frame = NSRect(
                x: x,
                y: screenHeight - y - height,
                width: max(4, width),
                height: max(4, height)
            )

            let window = self.overlayWindow ?? {
                let created = NSWindow(
                    contentRect: frame,
                    styleMask: [.borderless],
                    backing: .buffered,
                    defer: false
                )
                created.isOpaque = false
                created.backgroundColor = .clear
                created.hasShadow = false
                created.ignoresMouseEvents = true
                created.level = .screenSaver
                created.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
                created.isReleasedWhenClosed = false
                let view = NSView(frame: NSRect(origin: .zero, size: frame.size))
                view.wantsLayer = true
                created.contentView = view
                self.overlayWindow = created
                return created
            }()

            window.setFrame(frame, display: false)
            window.contentView?.frame = NSRect(origin: .zero, size: frame.size)
            if let layer = window.contentView?.layer {
                layer.borderWidth = 2.5
                layer.borderColor = NSColor(
                    calibratedRed: 0.62, green: 0.45, blue: 1.0, alpha: 0.95
                ).cgColor
                layer.cornerRadius = 6
                layer.backgroundColor = NSColor(
                    calibratedRed: 0.62, green: 0.45, blue: 1.0, alpha: 0.14
                ).cgColor
            }
            // orderFront, never makeKey: pointing at something must not take
            // focus away from it.
            window.orderFront(nil)

            let dismiss = DispatchWorkItem { [weak self] in
                self?.overlayWindow?.orderOut(nil)
            }
            self.overlayDismissWork = dismiss
            DispatchQueue.main.asyncAfter(
                deadline: .now() + max(0.5, min(10.0, seconds)), execute: dismiss
            )
        }
    }

    private func companionURL() -> URL {
        URL(string: "http://127.0.0.1:8000/static/companion_chat.html?surface=companion")!
    }

    private func showCompanionChat() {
        if companionPanel == nil {
            let size = NSSize(width: 420, height: 380)
            let config = WKWebViewConfiguration()
            config.userContentController.add(self, name: "auraCompanion")
            let webView = WKWebView(
                frame: NSRect(origin: .zero, size: size), configuration: config
            )
            webView.setValue(false, forKey: "drawsBackground")
            webView.uiDelegate = self

            let panel = KeyablePanel(
                contentRect: NSRect(origin: .zero, size: size),
                // Titled would give it a chrome bar this window does not
                // want, and .nonactivatingPanel is wrong HERE: unlike the
                // bubble, this window exists to be typed into, and a text
                // field you cannot focus is not a chat window.
                //
                // Omitting .nonactivatingPanel was necessary and not
                // sufficient. AppKit returns canBecomeKey == false for a
                // .borderless window regardless of style mask, so
                // makeKeyAndOrderFront below never actually made it key and
                // the composer could not take a keystroke — reported live,
                // 2026-08-10: "i cant type in the mini chat". KeyablePanel
                // overrides exactly that one property.
                styleMask: [.borderless, .fullSizeContentView, .resizable],
                backing: .buffered,
                defer: false
            )
            panel.isFloatingPanel = true
            panel.level = .floating
            panel.backgroundColor = .clear
            panel.isOpaque = false
            panel.hasShadow = true
            panel.isMovableByWindowBackground = true
            // NSPanel defaults hidesOnDeactivate to TRUE — unlike NSWindow.
            // Unset, every click into another app ordered the companion out,
            // which reads as the window closing itself. Reported live
            // 2026-08-10: "when i click on another window, the companion goes
            // away". The bubble sets this explicitly; this window never did.
            panel.hidesOnDeactivate = false
            panel.minSize = NSSize(width: 340, height: 260)
            panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            panel.contentView = webView
            panel.isReleasedWhenClosed = false
            panel.delegate = self
            panel.setFrameOrigin(companionOrigin(for: size))
            // 37pt: the title bar's 8pt padding, 20pt glyph, 8pt padding and
            // its 1pt rule — the strip the page styles as its drag handle.
            installWindowDrag(on: webView, topStrip: 37)

            companionPanel = panel
            companionWebView = webView
        }

        // Keep one loaded page for the life of the native host. Reloading on
        // every open erased the restrained transcript and created a fresh chat
        // session, so a follow-up could lose the thing it referred to.
        if companionWebView?.url == nil {
            companionWebView?.load(
                URLRequest(url: companionURL(), cachePolicy: .reloadIgnoringLocalCacheData)
            )
        }
        orderBubbleOut()
        chosenSurface = "companion"
        postAmbientMode("window")
        // makeKey, because this one is for typing into. KeyablePanel is what
        // lets that actually take effect on a borderless window.
        companionPanel?.makeKeyAndOrderFront(nil)
        if let panel = companionPanel { matchBackingScale(for: panel) }
        activateLauncherSurface()
        postCompanionVisibility(true)
        noteSurface("chat shown")
    }

    private func hideCompanionChat(restoringBubble: Bool = true) {
        companionPanel?.orderOut(nil)
        noteSurface("chat ordered out, restoring bubble \(restoringBubble)")
        // Ordering a WKWebView out does not make the page "hidden" by any
        // measure the page can take for itself, and it keeps running: a turn
        // started here and then collapsed is answered into a window nobody is
        // looking at. Only the host knows, so only the host can say.
        postCompanionVisibility(false)
        if restoringBubble && !desktopWindowIsVisible() {
            showBubble()
        }
    }

    private func postCompanionVisibility(_ visible: Bool) {
        let script = """
        window.dispatchEvent(new CustomEvent('aura-companion-visibility', \
        { detail: { visible: \(visible ? "true" : "false") } }));
        """
        companionWebView?.evaluateJavaScript(script, completionHandler: nil)
    }

    private func companionOrigin(for size: NSSize) -> NSPoint {
        // Directly above the bubble when there is one, so the window opens
        // where the person's attention already is rather than centring on a
        // screen they were not looking at.
        if let bubble = bubblePanel {
            let frame = bubble.frame
            return NSPoint(x: frame.minX, y: frame.maxY + 10)
        }
        guard let screen = NSScreen.main else { return NSPoint(x: 60, y: 60) }
        let visible = screen.visibleFrame
        return NSPoint(x: visible.minX + 24, y: visible.minY + 100)
    }

    /// One line per change of surface, read when a surface comes back or never
    /// goes. 14 November 2026: with the restrained chat up, reopening the app
    /// and then FULL left the chat over her window, and nothing recorded which
    /// of the launcher's surface changes ran.
    private func noteSurface(_ what: String) {
        let url = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".aura/logs/launcher-surfaces.log")
        let line = "\(ISO8601DateFormatter().string(from: Date())) \(what) | window=\(desktopWindow?.isVisible == true)"
            + " chat=\(companionPanel?.isVisible == true) bubble=\(bubblePanel?.isVisible == true)"
            + " chosen=\(chosenSurface) active=\(NSApp.isActive)\n"
        // A day of ordinary use is a few hundred lines; past a megabyte it starts again.
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
        if size < 1_000_000, let handle = try? FileHandle(forWritingTo: url) {
            handle.seekToEndOfFile()
            handle.write(Data(line.utf8))
            try? handle.close()
        } else {
            try? Data(line.utf8).write(to: url)
        }
    }

    func windowDidBecomeKey(_ notification: Notification) {
        let window = notification.object as? NSWindow
        noteSurface("key: \(window === companionPanel ? "chat" : window === desktopWindow ? "desktop" : "other")")
        keepTheCompanionToTheChosenSurface(notification)
    }

    func windowDidChangeOcclusionState(_ notification: Notification) {
        keepTheCompanionToTheChosenSurface(notification)
    }

    /// The restrained chat stays away while another surface is the one chosen.
    ///
    /// Written on 14 November 2026 for the chat that came back over her window,
    /// on the guess that AppKit restored it. launcher-surfaces.log then showed
    /// the cause was a late "open" from the bubble (see the "open" case). This
    /// stays as the rule itself: any way the chat comes back uninvited, it goes.
    private func keepTheCompanionToTheChosenSurface(_ notification: Notification) {
        guard let panel = companionPanel, (notification.object as? NSWindow) === panel,
              chosenSurface != "companion", panel.isVisible else { return }
        panel.orderOut(nil)
        noteSurface("chat came back while \(chosenSurface) was chosen; ordered out")
    }

    func windowWillClose(_ notification: Notification) {
        guard (notification.object as? NSWindow) === desktopWindow else { return }
        desktopWindowOpen = false
        chosenSurface = "bubble"
        noteSurface("desktop window closed")
        // She does not leave when the window does. Closing the window is a
        // request for less surface area, not for her to stop; the bubble is
        // what "still here, out of the way" looks like.
        showBubble()
    }

    private func bootMarkerAge() -> TimeInterval? {
        guard let text = try? String(contentsOf: bootMarkerFile, encoding: .utf8) else {
            return nil
        }
        guard let epoch = Double(text.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            return nil
        }
        return Date().timeIntervalSince1970 - epoch
    }

    private func bootMarkerIsFresh() -> Bool {
        guard let age = bootMarkerAge() else {
            return false
        }
        return age >= 0 && age < bootMarkerTTL
    }

    private func terminalHandoffAge() -> TimeInterval? {
        guard let text = try? String(contentsOf: terminalHandoffMarkerFile, encoding: .utf8) else {
            return nil
        }
        guard let epoch = Double(text.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            return nil
        }
        return Date().timeIntervalSince1970 - epoch
    }

    private func terminalHandoffIsFresh() -> Bool {
        guard let age = terminalHandoffAge() else {
            return false
        }
        return age >= 0 && age < terminalHandoffWindow
    }

    private func guiWindowLaunchAge() -> TimeInterval? {
        guard let text = try? String(contentsOf: guiWindowMarkerFile, encoding: .utf8) else {
            return nil
        }
        guard let epoch = Double(text.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            return nil
        }
        return Date().timeIntervalSince1970 - epoch
    }

    private func guiWindowLaunchIsFresh() -> Bool {
        guard let age = guiWindowLaunchAge() else {
            return false
        }
        return age >= 0 && age < guiWindowLaunchWindow
    }

    private func markGuiWindowLaunch() {
        let payload = "\(Date().timeIntervalSince1970)\n"
        try? payload.write(to: guiWindowMarkerFile, atomically: true, encoding: .utf8)
    }

    private func clearGuiWindowLaunchMarker() {
        try? fileManager.removeItem(at: guiWindowMarkerFile)
    }

    private func guiWindowHelperIsRunning() -> Bool {
        spawnedProcessesLock.lock()
        defer { spawnedProcessesLock.unlock() }
        return spawnedProcesses.contains { proc in
            proc.isRunning && (proc.arguments ?? []).contains("--gui-window")
        }
    }

    private func desktopWindowLaunchInProgress() -> Bool {
        desktopWindowIsVisible() || guiWindowHelperIsRunning() || guiWindowLaunchIsFresh()
    }

    private func runtimeLockFileURL() -> URL {
        lockDirectory.appendingPathComponent("orchestrator.lock")
    }

    private func parseRuntimeLockPID(_ text: String) -> Int32? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return nil
        }
        if let firstLine = trimmed.split(whereSeparator: \.isNewline).first,
           let pid = Int32(String(firstLine).trimmingCharacters(in: .whitespacesAndNewlines)),
           pid > 0 {
            return pid
        }
        guard let data = trimmed.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data),
              let payload = object as? [String: Any] else {
            return nil
        }
        if let pid = payload["pid"] as? Int, pid > 0 {
            return Int32(pid)
        }
        if let pid = payload["pid"] as? String,
           let parsed = Int32(pid),
           parsed > 0 {
            return parsed
        }
        return nil
    }

    private func runtimeLockIndicatesLiveProcess() -> Bool {
        let lockFile = runtimeLockFileURL()
        guard let text = try? String(contentsOf: lockFile, encoding: .utf8) else {
            return false
        }
        guard let pid = parseRuntimeLockPID(text) else {
            return false
        }
        return kill(pid, 0) == 0 || errno == EPERM
    }

    private func fetchBootSnapshotSynchronously(timeout: TimeInterval = 1.2) -> BootSnapshot? {
        let request = URLRequest(
            url: URL(string: "http://127.0.0.1:8000/api/health/boot")!,
            cachePolicy: .reloadIgnoringLocalCacheData,
            timeoutInterval: timeout
        )
        let semaphore = DispatchSemaphore(value: 0)
        var snapshot: BootSnapshot?
        let task = session.dataTask(with: request) { data, response, _ in
            snapshot = Self.parseSnapshot(data: data, response: response)
            semaphore.signal()
        }
        task.resume()
        if semaphore.wait(timeout: .now() + timeout + 0.2) == .timedOut {
            task.cancel()
            return nil
        }
        return snapshot
    }

    private func existingRuntimeIsObservable() -> Bool {
        guard runtimeLockIndicatesLiveProcess() else {
            return false
        }
        guard let snapshot = fetchBootSnapshotSynchronously() else {
            // A long foreground generation can miss the short launcher poll.
            // Preserve the lock when health is merely unavailable; only an
            // explicit boot contract failure is allowed to trigger cleanup.
            return true
        }
        if let reason = snapshot.staleRuntimeFailureReason
            ?? snapshot.replacementReason(expectedSemver: bundledSemver) {
            _ = forceStopAuraProcess(preserveResidentLauncher: true)
            clearBootMarker()
            clearTerminalHandoffMarker()
            lastSnapshot = nil
            forcedRelaunchAttempted = false
            autoDesktopOpenTriggered = false
            spawnedFreshRuntime = false
            DispatchQueue.main.async { [weak self] in
                self?.footerLabel.stringValue = "Replaced stale Aura runtime before launch: \(reason)"
            }
            return false
        }
        return true
    }

    private func bootMarkerIsStaleWithoutRuntime() -> Bool {
        guard let age = bootMarkerAge(), age >= staleMarkerWithoutRuntimeWindow else {
            return false
        }
        return !runtimeLockIndicatesLiveProcess()
    }

    private func terminalHandoffIsStaleWithoutRuntime() -> Bool {
        guard let age = terminalHandoffAge(), age >= staleMarkerWithoutRuntimeWindow else {
            return false
        }
        return !runtimeLockIndicatesLiveProcess()
    }

    private func writeBootMarker() {
        let text = String(Date().timeIntervalSince1970)
        try? text.write(to: bootMarkerFile, atomically: true, encoding: .utf8)
    }

    private func clearBootMarker() {
        try? fileManager.removeItem(at: bootMarkerFile)
    }

    private func writeTerminalHandoffMarker() {
        let text = String(Date().timeIntervalSince1970)
        try? text.write(to: terminalHandoffMarkerFile, atomically: true, encoding: .utf8)
    }

    private func clearTerminalHandoffMarker() {
        try? fileManager.removeItem(at: terminalHandoffMarkerFile)
    }

    private func launchAuraIfNeeded(forceRelaunch: Bool = false) -> LaunchAttemptResult {
        if ProcessInfo.processInfo.environment["AURA_LAUNCHER_SKIP_SPAWN"] == "1" {
            return .observingExistingBoot
        }

        return withSpawnLock {
            // Health polling can time out while the Python event loop is busy
            // generating a long reply. The orchestrator PID lock is the
            // authoritative process-liveness signal; never spawn a second
            // kernel merely because one HTTP poll missed its one-second SLA.
            if !forceRelaunch && self.existingRuntimeIsObservable() {
                return .observingExistingBoot
            }
            if !forceRelaunch && self.bootMarkerIsStaleWithoutRuntime() {
                self.clearBootMarker()
            }
            if !forceRelaunch && self.terminalHandoffIsStaleWithoutRuntime() {
                self.clearTerminalHandoffMarker()
            }

            if !forceRelaunch && (self.bootMarkerIsFresh() || self.terminalHandoffIsFresh()) {
                return .observingExistingBoot
            }

            self.writeBootMarker()
            do {
                try self.spawnAuraProcess(forceRelaunch: forceRelaunch)
                return .launched
            } catch {
                self.clearBootMarker()
                self.clearTerminalHandoffMarker()
                return .failed(error.localizedDescription)
            }
        } ?? .observingExistingBoot
    }

    private func withSpawnLock(_ body: () -> LaunchAttemptResult) -> LaunchAttemptResult? {
        let fd = open(spawnLockFile.path, O_CREAT | O_RDWR, 0o644)
        guard fd != -1 else {
            return body()
        }
        defer { close(fd) }

        if flock(fd, LOCK_EX | LOCK_NB) != 0 {
            return nil
        }
        defer { flock(fd, LOCK_UN) }
        return body()
    }

    private func spawnAuraProcess(forceRelaunch: Bool = false) throws {
        guard fileManager.fileExists(atPath: auraMainScript.path) else {
            throw NSError(domain: "AuraLauncher", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "aura_main.py is missing from the Aura repo.",
            ])
        }

        let directArguments = forceRelaunch
            ? ["-u", auraMainScript.path, "--desktop", "--reboot"]
            : ["-u", auraMainScript.path, "--desktop"]
        do {
            try spawnAuraSubprocess(arguments: directArguments)
        } catch {
            if requiresProtectedFolderFallback() {
                try spawnDetachedViaShell(arguments: forceRelaunch ? ["--reboot"] : [])
                return
            }
            throw error
        }
    }

    private func showFatalError(title: String, detail: String) {
        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.messageText = title
        alert.informativeText = detail
        alert.addButton(withTitle: "Open Logs")
        alert.addButton(withTitle: "Close")

        if alert.runModal() == .alertFirstButtonReturn {
            openLogs()
        }
        hideLauncherWindow()
    }


    @objc private func forceStopAura() {
        explicitStopInProgress = true
        renderTitle("Stopping Aura")
        renderStatus(
            detail: "Forcing Aura to stop and clearing launcher locks…",
            footer: "Use this if Aura gets stuck, keeps ports occupied, or won’t fully exit.",
            progress: 8.0,
            phase: "forcing stop",
            badgeStyle: .rose,
        )
        launchInFlight = true

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let detail = self.forceStopAuraProcess()
            DispatchQueue.main.async {
                self.launchInFlight = false
                self.clearBootMarker()
                self.clearTerminalHandoffMarker()
                self.lastSnapshot = nil
                self.forcedRelaunchAttempted = false
                self.autoDesktopOpenTriggered = false
                self.spawnedFreshRuntime = false
                self.renderTitle("Aura has been stopped")
                self.renderStatus(
                    detail: "Aura was force-stopped and the launcher reset its handoff state.",
                    footer: detail,
                    progress: 0.0,
                    phase: "stopped",
                    badgeStyle: .rose,
                )
            }
        }
    }

    private func forceStopAuraProcess(preserveResidentLauncher: Bool = false) -> String {
        explicitStopInProgress = true
        let cleanupScript = auraRoot.appendingPathComponent("aura_cleanup.py")
        let logHandle: FileHandle?
        do {
            logHandle = try openLogHandle()
        } catch {
            return "Aura stop failed before cleanup logging could start: \(error.localizedDescription)"
        }

        func runTool(arguments: [String], timeout: TimeInterval = 45.0) -> Bool {
            let proc = Process()
            proc.executableURL = pythonExecutable
            proc.arguments = arguments
            proc.currentDirectoryURL = auraRoot
            var env = baseAuraEnvironment()
            if preserveResidentLauncher {
                env["AURA_STOP_PRESERVE_RESIDENT_LAUNCHER"] = "1"
                env["AURA_STOP_GRACE_SECONDS"] = env["AURA_STOP_GRACE_SECONDS"] ?? "18"
            }
            proc.environment = env
            proc.standardOutput = logHandle
            proc.standardError = logHandle
            do {
                try proc.run()
                let deadline = Date().addingTimeInterval(timeout)
                while proc.isRunning && Date() < deadline {
                    Thread.sleep(forTimeInterval: 0.05)
                }
                if proc.isRunning {
                    if let data = "Aura stop helper timed out after \(timeout)s: \(arguments.joined(separator: " "))\n"
                        .data(using: .utf8) {
                        logHandle?.write(data)
                    }
                    proc.terminate()
                    let terminateDeadline = Date().addingTimeInterval(2.0)
                    while proc.isRunning && Date() < terminateDeadline {
                        Thread.sleep(forTimeInterval: 0.05)
                    }
                    if proc.isRunning {
                        kill(proc.processIdentifier, SIGKILL)
                    }
                    return false
                }
                return proc.terminationStatus == 0
            } catch {
                return false
            }
        }

        let stopOK = runTool(arguments: ["-u", auraMainScript.path, "--stop"])
        let cleanupOK = fileManager.fileExists(atPath: cleanupScript.path)
            ? runTool(arguments: [cleanupScript.path], timeout: 20.0)
            : false

        if stopOK && cleanupOK {
            return "Aura’s runtime, workers, and stale locks were all cleared."
        }
        if cleanupOK {
            return "Aura needed the aggressive cleanup path, but the runtime and stale locks were cleared."
        }
        if stopOK {
            return "Aura’s main runtime stopped, but cleanup reported issues. Check the logs if ports still look busy."
        }
        return "The emergency stop path reported issues. Open the logs if Aura still appears to be running."
    }

    @objc private func openLogs() {
        NSWorkspace.shared.open(logFile)
    }

    @objc private func openDesktopWindow() {
        if let snapshot = lastSnapshot,
           snapshot.replacementReason(expectedSemver: bundledSemver) != nil,
           !launchInFlight {
            forcedRelaunchAttempted = false
            autoDesktopOpenTriggered = false
            beginForcedRelaunch(reason: "Refreshing Aura before opening the desktop window.")
            return
        }
        if terminalHandoffIsFresh() {
            footerLabel.stringValue = "Aura is already handling the desktop-window request. Give it a moment before trying again."
            return
        }
        if desktopWindowLaunchInProgress() {
            footerLabel.stringValue = "Aura’s desktop window is already open or opening. I’m keeping this launch single-flight."
            if desktopWindowIsVisible() {
                openNativeDesktopWindow()
            }
            return
        }
        if existingRuntimeIsObservable() {
            openNativeDesktopWindow()
            return
        }

        footerLabel.stringValue = "Aura is still booting. The desktop window will open when the live runtime is observable."
    }

    @objc private func openBrowser() {
        let build = bundledSemver.isEmpty ? "live" : bundledSemver
        let ts = Int(Date().timeIntervalSince1970)
        if let url = URL(string: "http://127.0.0.1:8000/?build=\(build)&ts=\(ts)") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func closeLauncher() {
        hideLauncherWindow()
    }

    private func spawnAuxiliaryAura(arguments: [String]) throws {
        let directArguments = ["-u", auraMainScript.path] + normalizedDirectCLIArguments(arguments)
        do {
            try spawnAuraSubprocess(arguments: directArguments)
        } catch {
            if requiresProtectedFolderFallback() {
                if terminalHandoffIsFresh() {
                    return
                }
                try spawnDetachedViaShell(arguments: arguments)
                return
            }
            throw error
        }
    }

    private func spawnAuraSubprocess(arguments: [String]) throws {
        let proc = Process()
        proc.executableURL = pythonExecutable
        proc.arguments = arguments
        proc.currentDirectoryURL = auraRoot
        proc.environment = baseAuraEnvironment()
        let logHandle = try openLogHandle()
        proc.standardOutput = logHandle
        proc.standardError = logHandle
        try proc.run()
        trackSpawnedProcess(proc)
    }

    private func trackSpawnedProcess(_ proc: Process) {
        let pid = proc.processIdentifier
        spawnedProcessesLock.lock()
        spawnedProcesses.removeAll { $0.processIdentifier == pid }
        spawnedProcesses.append(proc)
        spawnedProcessesLock.unlock()
        proc.terminationHandler = { [weak self] finished in
            self?.untrackSpawnedProcess(pid: finished.processIdentifier)
        }
    }

    private func untrackSpawnedProcess(pid: Int32) {
        spawnedProcessesLock.lock()
        spawnedProcesses.removeAll { $0.processIdentifier == pid }
        spawnedProcessesLock.unlock()
    }

    private func terminateSpawnedProcesses() {
        spawnedProcessesLock.lock()
        let processes = spawnedProcesses
        spawnedProcesses.removeAll()
        spawnedProcessesLock.unlock()

        for proc in processes where proc.isRunning {
            proc.terminate()
        }

        let configuredGrace = ProcessInfo.processInfo.environment["AURA_LAUNCHER_CHILD_TERMINATION_GRACE_S"]
            .flatMap(TimeInterval.init) ?? 18.0
        let deadline = Date().addingTimeInterval(min(30.0, max(5.0, configuredGrace)))
        for proc in processes where proc.isRunning {
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if proc.isRunning {
                kill(proc.processIdentifier, SIGKILL)
                let reapDeadline = Date().addingTimeInterval(2.0)
                while proc.isRunning && Date() < reapDeadline {
                    Thread.sleep(forTimeInterval: 0.05)
                }
            }
        }
    }

    @discardableResult
    private func autoOpenDesktopWindowIfNeeded() -> Bool {
        if autoDesktopOpenTriggered {
            // Readiness is a maintained user-surface invariant, not a one-shot
            // launch event. AppKit or WebKit can discard a window after the
            // initial handoff while the runtime remains healthy. If every Aura
            // surface is gone, reconstruct the retained primary window on the
            // next health poll instead of leaving a headless desktop runtime.
            if !theSurfaceThePersonChoseIsUp() {
                return frontPrimaryWindow()
            }
            return true
        }
        // A terminal handoff only owns runtime startup. Once the runtime is
        // observable, it is not evidence that any GUI surface exists.
        if terminalHandoffIsFresh() && !existingRuntimeIsObservable() {
            return true
        }
        if desktopWindowLaunchInProgress() {
            autoDesktopOpenTriggered = true
            if desktopWindowIsVisible() {
                openNativeDesktopWindow()
            }
            return visibleInteractiveSurfaceExists() || frontPrimaryWindow()
        }
        openNativeDesktopWindow()
        return visibleInteractiveSurfaceExists()
    }
}

if let bridgeIndex = CommandLine.arguments.firstIndex(of: nativeBridgeFlag) {
    let payloadIndex = CommandLine.arguments.index(after: bridgeIndex)
    guard payloadIndex < CommandLine.arguments.endIndex,
          let data = CommandLine.arguments[payloadIndex].data(using: .utf8),
          let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
        bridgeJSON(["ok": false, "error": "invalid_bridge_payload"], status: 2)
    }
    runNativeDesktopBridge(payload: payload)
} else {
    let app = NSApplication.shared
    let delegate = AuraLauncherDelegate()
    app.delegate = delegate
    app.setActivationPolicy(.regular)
    // NSApplication.delegate is weak. Keep the owner alive for the complete
    // event loop so reopen observers, health timers, and window references do
    // not disappear after launch initialization.
    withExtendedLifetime(delegate) {
        app.run()
    }
}
