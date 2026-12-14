//! OpenXLA の PJRT C API を呼び出す接続層。
//!
//! PJRT プラグインの共有ライブラリを実行時に読み込み、StableHLO の MLIR テキストを
//! コンパイルしてデバイスで実行する。
//! 扱う操作は、クライアントの作成、コンパイル（単一デバイス固定およびポータブル）、
//! ホストとデバイス間のバッファ転送、デバイス指定実行に限る。
//!
//! 読み込んだプラグインは、プロセス終了まで解放しない。
//! PJRT プラグインはスレッドを持つため、実行中のアンロードを安全に扱えない。
//! クライアント、実行可能体、バッファは複数スレッドから共有して利用できる。

#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    unnecessary_transmutes,
    clippy::all
)]
#[rustfmt::skip]
mod sys;

use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::fmt;
use std::mem::{ManuallyDrop, offset_of, size_of};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;

/// PJRT の呼び出しやプラグインの読み込みで発生したエラー。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    message: String,
}

impl Error {
    fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }

    /// エラーの説明文を返す。
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// PJRT 接続層の結果型。
pub type Result<T> = std::result::Result<T, Error>;

/// ホストとデバイスの間で転送できる要素型。
///
/// PJRT のバッファ型とホスト側の Rust 型を対応させる。
pub trait Element: Copy + private::Sealed {
    /// 対応する PJRT のバッファ型。
    const BUFFER_TYPE: u32;

    /// 任意のビット列をネイティブエンディアンの値として安全に解釈できるか。
    ///
    /// `bool` は 0/1 以外のバイト列が未定義動作になるため `false` とし、
    /// `u8` 経由で変換する。
    const DIRECT_TO_HOST: bool = true;

    /// ネイティブエンディアンのバイト列から値を復元する。
    fn from_ne_bytes(bytes: &[u8]) -> Self;
}

mod private {
    pub trait Sealed {}
}

macro_rules! impl_numeric_element {
    ($($ty:ty => $buffer_type:ident),* $(,)?) => {
        $(
            impl private::Sealed for $ty {}

            impl Element for $ty {
                const BUFFER_TYPE: u32 = sys::$buffer_type;

                fn from_ne_bytes(bytes: &[u8]) -> Self {
                    let mut raw = [0; size_of::<$ty>()];
                    raw.copy_from_slice(bytes);
                    <$ty>::from_ne_bytes(raw)
                }
            }
        )*
    };
}

impl_numeric_element! {
    i8 => PJRT_Buffer_Type_PJRT_Buffer_Type_S8,
    i16 => PJRT_Buffer_Type_PJRT_Buffer_Type_S16,
    i32 => PJRT_Buffer_Type_PJRT_Buffer_Type_S32,
    i64 => PJRT_Buffer_Type_PJRT_Buffer_Type_S64,
    u8 => PJRT_Buffer_Type_PJRT_Buffer_Type_U8,
    u16 => PJRT_Buffer_Type_PJRT_Buffer_Type_U16,
    u32 => PJRT_Buffer_Type_PJRT_Buffer_Type_U32,
    u64 => PJRT_Buffer_Type_PJRT_Buffer_Type_U64,
    f32 => PJRT_Buffer_Type_PJRT_Buffer_Type_F32,
}

impl private::Sealed for bool {}

impl Element for bool {
    const BUFFER_TYPE: u32 = sys::PJRT_Buffer_Type_PJRT_Buffer_Type_PRED;
    const DIRECT_TO_HOST: bool = false;

    fn from_ne_bytes(bytes: &[u8]) -> Self {
        bytes[0] != 0
    }
}

/// 単一レプリカ、単一パーティションでコンパイルする CompileOptionsProto の直列化。
///
/// executable_build_options（フィールド 3）に device_ordinal（1）= -1、
/// num_replicas（4）= 1、num_partitions（5）= 1 を設定する。
const COMPILE_OPTIONS: &[u8] = &[
    0x1a, 0x0f, 0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0x20, 0x01, 0x28,
    0x01,
];

/// 実行時にデバイスを指定できるポータブル実行可能体としてコンパイルする
/// CompileOptionsProto の直列化。
///
/// [`COMPILE_OPTIONS`] に加えて compile_portable_executable（フィールド 4）= true を設定する。
const PORTABLE_COMPILE_OPTIONS: &[u8] = &[
    0x1a, 0x0f, 0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0x20, 0x01, 0x28,
    0x01, 0x20, 0x01,
];

/// PJRT の引数構造体をゼロで初期化する。
///
/// # Safety
///
/// `T` は全ビット 0 を有効な値とする `sys` の PJRT 引数構造体でなければならない。
unsafe fn zeroed_args<T: Copy>() -> T {
    // SAFETY: 呼び出し側が全ビット 0 の有効性を保証する。
    unsafe { std::mem::zeroed() }
}

/// PJRT API の関数ポインタを Option で読み出す。
///
/// 古い版のプラグインの PJRT_Api はバインディングの構造体より短いため、構造体全体への参照を作らず、
/// プラグインの struct_size に収まるフィールドだけを raw pointer で読む。
/// フィールドが struct_size の外にある場合と、プラグインが null を入れている場合は None になる。
macro_rules! api_entry {
    ($plugin:expr, $name:ident) => {{
        let plugin: &Plugin = &$plugin;
        let end = offset_of!(sys::PJRT_Api, $name) + size_of::<sys::$name>();
        if plugin.api_size < end {
            None
        } else {
            // SAFETY: プラグインの PJRT_Api は api_size バイトを持ち、直前の検査でフィールドはその範囲に収まる。
            unsafe { ptr::read(&raw const (*plugin.api).$name) }
        }
    }};
}

/// PJRT API の関数ポインタを取り出す。
///
/// プラグインがその関数を提供しない場合はエラーにする。
macro_rules! api_fn {
    ($plugin:expr, $name:ident) => {
        api_entry!($plugin, $name)
            .ok_or_else(|| Error::new(concat!("plugin does not provide ", stringify!($name))))?
    };
}

/// 読み込んだ PJRT プラグイン。
pub struct Plugin {
    /// プラグインが返した PJRT_Api。参照にはせず、api_entry! で範囲を確かめて読む。
    api: *const sys::PJRT_Api,
    /// プラグインの PJRT_Api の struct_size。
    api_size: usize,
    /// プラグインの PJRT C API の版 (major, minor)。
    api_version: (i32, i32),
    _library: ManuallyDrop<Library>,
}

// SAFETY: PJRT_Api の関数テーブルとロード済み共有ライブラリはプロセス終了まで不変で生存する。
// 読み込む PJRT プラグイン（OpenXLA CPU / TPU / CUDA プラグイン等）は PJRT C API のスレッド安全性契約
// （複数スレッドからの同時クライアント操作・同時実行・任意スレッドでの破棄）を満たすことを前提とする。
unsafe impl Send for Plugin {}
// SAFETY: 上記のとおり、PJRT C API の関数テーブルは複数スレッドから同時に参照できる。
unsafe impl Sync for Plugin {}

impl Plugin {
    /// 共有ライブラリから PJRT プラグインを読み込み、初期化する。
    ///
    /// 読み込むプラグインは OpenXLA PJRT C API のスレッド安全性契約（複数スレッドからの同時実行、
    /// バッファ操作、および作成スレッド以外でのオブジェクト破棄）を満たす必要がある。
    ///
    /// # Errors
    ///
    /// ライブラリの読み込み、GetPjrtApi の取得、API の major version の照合、
    /// PJRT_Plugin_Initialize のいずれかに失敗した場合にエラーを返す。
    pub fn load(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        static LOADED_PLUGINS: OnceLock<Mutex<HashMap<usize, Result<Arc<Plugin>>>>> =
            OnceLock::new();
        let path = path.as_ref();
        // SAFETY: PJRT プラグインの初期化処理は、読み込みと GetPjrtApi の呼び出しを許容する。
        let library = unsafe { Library::new(path) }
            .map_err(|error| Error::new(format!("failed to load {}: {error}", path.display())))?;
        // SAFETY: GetPjrtApi は PJRT C API の規約により `const PJRT_Api* GetPjrtApi()` の型を持つ。
        let get_api =
            *unsafe { library.get::<unsafe extern "C" fn() -> *const sys::PJRT_Api>("GetPjrtApi") }
                .map_err(|error| Error::new(format!("GetPjrtApi not found: {error}")))?;
        // 経路や名前が異なっても、同じライブラリのシンボルを引いたら初期化結果を再利用する。
        let cache = LOADED_PLUGINS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .entry(get_api as usize)
            .or_insert_with(|| {
                // GetPjrtApi がスレッドを起動しても、失敗時を含めてアンロードしない。
                let library = ManuallyDrop::new(library);
                // SAFETY: 型は直前の取得で固定済みで、library は解放されない。
                Self::initialize(unsafe { get_api() }, library)
            })
            .clone()
    }

    fn initialize(api: *const sys::PJRT_Api, library: ManuallyDrop<Library>) -> Result<Arc<Self>> {
        if api.is_null() {
            return Err(Error::new("GetPjrtApi returned null"));
        }
        // SAFETY: api はプラグインが返した静的な PJRT_Api を指し、ライブラリを解放しないため有効なまま残る。
        // struct_size は全ての版の PJRT_Api の先頭にある。
        let api_size = unsafe { ptr::read(&raw const (*api).struct_size) };
        let version_end =
            offset_of!(sys::PJRT_Api, pjrt_api_version) + size_of::<sys::PJRT_Api_Version>();
        if api_size < version_end {
            return Err(Error::new(format!("PJRT_Api struct_size {api_size} is too small")));
        }
        // SAFETY: 直前の検査で pjrt_api_version はプラグインの PJRT_Api に収まる。
        let version = unsafe { ptr::read(&raw const (*api).pjrt_api_version) };
        let major = version.major_version;
        if major != sys::PJRT_API_MAJOR as i32 {
            return Err(Error::new(format!(
                "PJRT API major version mismatch: plugin {major}, header {}",
                sys::PJRT_API_MAJOR
            )));
        }
        let plugin = Arc::new(Self {
            api,
            api_size,
            api_version: (major, version.minor_version),
            _library: library,
        });
        plugin.validate_required_entries()?;
        let initialize = api_fn!(plugin, PJRT_Plugin_Initialize);
        // SAFETY: PJRT_Plugin_Initialize_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Plugin_Initialize_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Plugin_Initialize_Args_STRUCT_SIZE as usize;
        // SAFETY: args は PJRT_Plugin_Initialize_Args として初期化済み。
        plugin.check(unsafe { initialize(&mut args) })?;
        Ok(plugin)
    }

    /// 接続層が実行時・解放時に必須とする PJRT C API エントリを事前に検証する。
    ///
    /// 特に `PJRT_Event_Await` 等の欠落により非同期転送完了を待たずにホスト領域を解放する
    /// 経路を防ぐため、ロード時に一括で確認する。
    fn validate_required_entries(&self) -> Result<()> {
        let _ = api_fn!(self, PJRT_Plugin_Initialize);
        let _ = api_fn!(self, PJRT_Error_Destroy);
        let _ = api_fn!(self, PJRT_Error_Message);
        let _ = api_fn!(self, PJRT_Event_Destroy);
        let _ = api_fn!(self, PJRT_Event_Await);
        let _ = api_fn!(self, PJRT_Client_Create);
        let _ = api_fn!(self, PJRT_Client_Destroy);
        let _ = api_fn!(self, PJRT_Client_AddressableDevices);
        let _ = api_fn!(self, PJRT_Client_Compile);
        let _ = api_fn!(self, PJRT_Client_BufferFromHostBuffer);
        let _ = api_fn!(self, PJRT_LoadedExecutable_Destroy);
        let _ = api_fn!(self, PJRT_LoadedExecutable_GetExecutable);
        let _ = api_fn!(self, PJRT_LoadedExecutable_Execute);
        let _ = api_fn!(self, PJRT_Executable_Destroy);
        let _ = api_fn!(self, PJRT_Executable_NumOutputs);
        let _ = api_fn!(self, PJRT_Buffer_Destroy);
        let _ = api_fn!(self, PJRT_Buffer_ElementType);
        let _ = api_fn!(self, PJRT_Buffer_Dimensions);
        let _ = api_fn!(self, PJRT_Buffer_ToHostBuffer);
        Ok(())
    }

    /// プラグインが実装する PJRT C API の版を (major, minor) で返す。
    pub fn api_version(&self) -> (i32, i32) {
        self.api_version
    }

    /// バインディング生成に使った PJRT C API ヘッダの版を (major, minor) で返す。
    pub fn header_version() -> (i32, i32) {
        (sys::PJRT_API_MAJOR as i32, sys::PJRT_API_MINOR as i32)
    }

    /// プラグインのクライアントを既定のオプションで作成する。
    ///
    /// # Errors
    ///
    /// PJRT_Client_Create が失敗した場合、またはアドレス可能なデバイスがない場合にエラーを返す。
    pub fn create_client(self: &Arc<Self>) -> Result<Client> {
        let create = api_fn!(self, PJRT_Client_Create);
        // SAFETY: PJRT_Client_Create_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Client_Create_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Client_Create_Args_STRUCT_SIZE as usize;
        // SAFETY: args は PJRT_Client_Create_Args として初期化済みで、オプションとコールバックは指定しない。
        self.check(unsafe { create(&mut args) })?;
        if args.client.is_null() {
            return Err(Error::new("PJRT_Client_Create returned null client"));
        }
        let mut inner =
            ClientInner { plugin: Arc::clone(self), raw: args.client, devices: Vec::new() };
        let devices = inner.addressable_devices()?;
        if devices.is_empty() {
            return Err(Error::new("client has no addressable devices"));
        }
        inner.devices = devices;
        Ok(Client { inner: Arc::new(inner) })
    }

    /// PJRT_Error を Result へ変換し、エラーオブジェクトを解放する。
    fn check(&self, error: *mut sys::PJRT_Error) -> Result<()> {
        if error.is_null() {
            return Ok(());
        }
        let mut message = String::from("PJRT error");
        if let Some(error_message) = api_entry!(self, PJRT_Error_Message) {
            // SAFETY: PJRT_Error_Message_Args は全ビット 0 を有効な値とする。
            let mut args: sys::PJRT_Error_Message_Args = unsafe { zeroed_args() };
            args.struct_size = sys::PJRT_Error_Message_Args_STRUCT_SIZE as usize;
            args.error = error;
            // SAFETY: error はプラグインが返した未解放の PJRT_Error。
            unsafe { error_message(&mut args) };
            // SAFETY: message は error と同じ寿命を持ち、message_size バイトの文字列を指す。
            message = unsafe { string_from_raw(args.message, args.message_size) };
        }
        self.destroy_error(error);
        Err(Error::new(message))
    }

    fn destroy_error(&self, error: *mut sys::PJRT_Error) {
        if error.is_null() {
            return;
        }
        if let Some(destroy) = api_entry!(self, PJRT_Error_Destroy) {
            // SAFETY: PJRT_Error_Destroy_Args は全ビット 0 を有効な値とする。
            let mut args: sys::PJRT_Error_Destroy_Args = unsafe { zeroed_args() };
            args.struct_size = sys::PJRT_Error_Destroy_Args_STRUCT_SIZE as usize;
            args.error = error;
            // SAFETY: error はプラグインが返した未解放の PJRT_Error で、以後使わない。
            unsafe { destroy(&mut args) };
        }
    }

    /// PJRT_Event の完了を待ち、イベントを解放する。
    fn await_event(&self, event: *mut sys::PJRT_Event) -> Result<()> {
        if event.is_null() {
            return Ok(());
        }
        let Some(await_fn) = api_entry!(self, PJRT_Event_Await) else {
            self.destroy_event(event);
            return Err(Error::new("plugin does not provide PJRT_Event_Await"));
        };
        // SAFETY: PJRT_Event_Await_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Event_Await_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Event_Await_Args_STRUCT_SIZE as usize;
        args.event = event;
        // SAFETY: event はプラグインが返した未解放の PJRT_Event。
        let result = self.check(unsafe { await_fn(&mut args) });
        self.destroy_event(event);
        result
    }

    fn destroy_event(&self, event: *mut sys::PJRT_Event) {
        let Some(destroy) = api_entry!(self, PJRT_Event_Destroy) else {
            return;
        };
        // SAFETY: PJRT_Event_Destroy_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Event_Destroy_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Event_Destroy_Args_STRUCT_SIZE as usize;
        args.event = event;
        // SAFETY: event はプラグインが返した未解放の PJRT_Event で、以後使わない。
        let error = unsafe { destroy(&mut args) };
        self.destroy_error(error);
    }
}

/// プラグインが所有する長さ付き文字列を複製する。
///
/// # Safety
///
/// data は null か、len バイト以上の読み取り可能な領域を指す。
unsafe fn string_from_raw(data: *const c_char, len: usize) -> String {
    if data.is_null() {
        return String::new();
    }
    // SAFETY: 呼び出し側が data と len の有効性を保証する。
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), len) };
    String::from_utf8_lossy(bytes).into_owned()
}

struct ClientInner {
    plugin: Arc<Plugin>,
    raw: *mut sys::PJRT_Client,
    devices: Vec<*mut sys::PJRT_Device>,
}

// SAFETY: PJRT_Client とそのアドレス可能デバイス列は、スレッド安全な PJRT プラグインの前提のもとで
// スレッド間移動および任意スレッドでの破棄ができる。
unsafe impl Send for ClientInner {}
// SAFETY: PJRT_Client の操作は PJRT C API のスレッド安全性契約のもとで並行呼び出し可能であり、
// devices は構築後不変。
unsafe impl Sync for ClientInner {}

impl ClientInner {
    fn device(&self, device_index: usize) -> Result<*mut sys::PJRT_Device> {
        self.devices.get(device_index).copied().ok_or_else(|| {
            Error::new(format!(
                "device index {device_index} out of range (addressable devices: {})",
                self.devices.len()
            ))
        })
    }

    fn addressable_devices(&self) -> Result<Vec<*mut sys::PJRT_Device>> {
        let devices_fn = api_fn!(self.plugin, PJRT_Client_AddressableDevices);
        // SAFETY: PJRT_Client_AddressableDevices_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Client_AddressableDevices_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Client_AddressableDevices_Args_STRUCT_SIZE as usize;
        args.client = self.raw;
        // SAFETY: client は生存中の PJRT_Client。
        self.plugin.check(unsafe { devices_fn(&mut args) })?;
        if args.addressable_devices.is_null() {
            return Ok(Vec::new());
        }
        // SAFETY: プラグインは client が所有する num_addressable_devices 個の配列を返す。
        let devices = unsafe {
            std::slice::from_raw_parts(args.addressable_devices, args.num_addressable_devices)
        };
        Ok(devices.to_vec())
    }
}

impl Drop for ClientInner {
    fn drop(&mut self) {
        let Some(destroy) = api_entry!(self.plugin, PJRT_Client_Destroy) else {
            return;
        };
        // SAFETY: PJRT_Client_Destroy_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Client_Destroy_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Client_Destroy_Args_STRUCT_SIZE as usize;
        args.client = self.raw;
        // SAFETY: バッファと実行可能体は ClientInner の Arc を保持するため、ここで最後の参照が外れる。
        let error = unsafe { destroy(&mut args) };
        self.plugin.destroy_error(error);
    }
}

/// PJRT クライアント。
///
/// デバイス指定のないコンパイルとバッファ転送は、最初のアドレス可能なデバイスを対象にする。
#[derive(Clone)]
pub struct Client {
    inner: Arc<ClientInner>,
}

impl Client {
    /// アドレス可能なデバイスの数を返す。
    pub fn device_count(&self) -> usize {
        self.inner.devices.len()
    }
    /// プラットフォーム名を返す。CPU プラグインは "cpu"、TPU プラグインは "tpu" を返す。
    ///
    /// # Errors
    ///
    /// PJRT_Client_PlatformName が失敗した場合にエラーを返す。
    pub fn platform_name(&self) -> Result<String> {
        let plugin = &self.inner.plugin;
        let name_fn = api_fn!(plugin, PJRT_Client_PlatformName);
        // SAFETY: PJRT_Client_PlatformName_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Client_PlatformName_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Client_PlatformName_Args_STRUCT_SIZE as usize;
        args.client = self.inner.raw;
        // SAFETY: client は生存中の PJRT_Client。
        plugin.check(unsafe { name_fn(&mut args) })?;
        // SAFETY: platform_name は client が所有し、platform_name_size バイトを持つ。
        Ok(unsafe { string_from_raw(args.platform_name, args.platform_name_size) })
    }

    /// プラットフォームの版を返す。
    ///
    /// # Errors
    ///
    /// PJRT_Client_PlatformVersion が失敗した場合にエラーを返す。
    pub fn platform_version(&self) -> Result<String> {
        let plugin = &self.inner.plugin;
        let version_fn = api_fn!(plugin, PJRT_Client_PlatformVersion);
        // SAFETY: PJRT_Client_PlatformVersion_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Client_PlatformVersion_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Client_PlatformVersion_Args_STRUCT_SIZE as usize;
        args.client = self.inner.raw;
        // SAFETY: client は生存中の PJRT_Client。
        plugin.check(unsafe { version_fn(&mut args) })?;
        // SAFETY: platform_version は client が所有し、platform_version_size バイトを持つ。
        Ok(unsafe { string_from_raw(args.platform_version, args.platform_version_size) })
    }

    /// アドレス可能なデバイスの種類名を列挙する。
    ///
    /// # Errors
    ///
    /// デバイス記述の取得が失敗した場合にエラーを返す。
    pub fn device_kinds(&self) -> Result<Vec<String>> {
        let plugin = &self.inner.plugin;
        let description_fn = api_fn!(plugin, PJRT_Device_GetDescription);
        let kind_fn = api_fn!(plugin, PJRT_DeviceDescription_Kind);
        let mut kinds = Vec::with_capacity(self.inner.devices.len());
        for &device in &self.inner.devices {
            // SAFETY: PJRT_Device_GetDescription_Args は全ビット 0 を有効な値とする。
            let mut description: sys::PJRT_Device_GetDescription_Args = unsafe { zeroed_args() };
            description.struct_size = sys::PJRT_Device_GetDescription_Args_STRUCT_SIZE as usize;
            description.device = device;
            // SAFETY: device は client が所有するアドレス可能なデバイス。
            plugin.check(unsafe { description_fn(&mut description) })?;
            // SAFETY: PJRT_DeviceDescription_Kind_Args は全ビット 0 を有効な値とする。
            let mut kind: sys::PJRT_DeviceDescription_Kind_Args = unsafe { zeroed_args() };
            kind.struct_size = sys::PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE as usize;
            kind.device_description = description.device_description;
            // SAFETY: device_description は device と同じ寿命を持つ。
            plugin.check(unsafe { kind_fn(&mut kind) })?;
            // SAFETY: device_kind は device が所有し、device_kind_size バイトを持つ。
            kinds.push(unsafe { string_from_raw(kind.device_kind, kind.device_kind_size) });
        }
        Ok(kinds)
    }

    /// StableHLO の MLIR テキストをコンパイルする。
    ///
    /// # Errors
    ///
    /// MLIR の解析、検証、コンパイルのいずれかが失敗した場合にエラーを返す。
    pub fn compile(&self, mlir: &str) -> Result<Executable> {
        self.compile_with_options(mlir, COMPILE_OPTIONS, false)
    }

    /// StableHLO の MLIR テキストをポータブル実行可能体としてコンパイルする。
    ///
    /// 返された実行可能体は [`Executable::execute_on_device`] で任意のアドレス可能デバイス上で実行できる。
    ///
    /// # Errors
    ///
    /// MLIR の解析、検証、コンパイルのいずれかが失敗した場合にエラーを返す。
    pub fn compile_portable(&self, mlir: &str) -> Result<Executable> {
        self.compile_with_options(mlir, PORTABLE_COMPILE_OPTIONS, true)
    }

    fn compile_with_options(
        &self,
        mlir: &str,
        options: &[u8],
        portable: bool,
    ) -> Result<Executable> {
        let plugin = &self.inner.plugin;
        let compile_fn = api_fn!(plugin, PJRT_Client_Compile);
        let format = "mlir";
        // SAFETY: PJRT_Program は全ビット 0 を有効な値とする。
        let mut program: sys::PJRT_Program = unsafe { zeroed_args() };
        program.struct_size = sys::PJRT_Program_STRUCT_SIZE as usize;
        // コンパイル時のプログラム文字列は入力専用で、プラグインは書き換えない。
        program.code = mlir.as_ptr().cast_mut().cast::<c_char>();
        program.code_size = mlir.len();
        program.format = format.as_ptr().cast::<c_char>();
        program.format_size = format.len();
        // SAFETY: PJRT_Client_Compile_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Client_Compile_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Client_Compile_Args_STRUCT_SIZE as usize;
        args.client = self.inner.raw;
        args.program = &program;
        args.compile_options = options.as_ptr().cast::<c_char>();
        args.compile_options_size = options.len();
        // SAFETY: program と compile_options は呼び出しの間だけ生存すればよい。
        plugin.check(unsafe { compile_fn(&mut args) })?;
        if args.executable.is_null() {
            return Err(Error::new("PJRT_Client_Compile returned null executable"));
        }
        let mut executable = Executable {
            client: Arc::clone(&self.inner),
            raw: args.executable,
            num_outputs: 0,
            portable,
            fixed_device: None,
        };
        executable.num_outputs = executable.query_num_outputs()?;
        if !portable {
            executable.fixed_device = Some(executable.query_fixed_device()?);
        }
        Ok(executable)
    }

    /// ホストの配列を、行優先の密な配置として最初のデバイスへ転送する。
    ///
    /// # Errors
    ///
    /// dims の要素数と data の長さが一致しない場合、または転送に失敗した場合にエラーを返す。
    pub fn buffer_from_host<T: Element>(&self, data: &[T], dims: &[i64]) -> Result<Buffer> {
        self.buffer_from_host_on_device(0, data, dims)
    }

    /// ホストの配列を、行優先の密な配置として指定したデバイスへ転送する。
    ///
    /// # Errors
    ///
    /// device_index が範囲外の場合、dims の要素数と data の長さが一致しない場合、
    /// または転送に失敗した場合にエラーを返す。
    pub fn buffer_from_host_on_device<T: Element>(
        &self,
        device_index: usize,
        data: &[T],
        dims: &[i64],
    ) -> Result<Buffer> {
        let device = self.inner.device(device_index)?;
        let element_count = element_count(dims)?;
        if element_count != data.len() {
            return Err(Error::new(format!(
                "host data has {} elements but dims {dims:?} require {element_count}",
                data.len()
            )));
        }
        let plugin = &self.inner.plugin;
        let transfer_fn = api_fn!(plugin, PJRT_Client_BufferFromHostBuffer);
        // SAFETY: PJRT_Client_BufferFromHostBuffer_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Client_BufferFromHostBuffer_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE as usize;
        args.client = self.inner.raw;
        args.data = data.as_ptr().cast::<c_void>();
        args.type_ = T::BUFFER_TYPE;
        args.dims = dims.as_ptr();
        args.num_dims = dims.len();
        args.host_buffer_semantics =
            sys::PJRT_HostBufferSemantics_PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
        args.device = device;
        // SAFETY: data と dims は転送完了イベントを待つまで生存する。
        plugin.check(unsafe { transfer_fn(&mut args) })?;
        if args.buffer.is_null() {
            let _ = plugin.await_event(args.done_with_host_buffer);
            return Err(Error::new("PJRT_Client_BufferFromHostBuffer returned null buffer"));
        }
        let buffer = Buffer { client: Arc::clone(&self.inner), raw: args.buffer, device };
        plugin.await_event(args.done_with_host_buffer)?;
        Ok(buffer)
    }
}

fn element_count(dims: &[i64]) -> Result<usize> {
    let mut has_zero = false;
    for &dim in dims {
        if dim < 0 {
            return Err(Error::new(format!("negative dim {dim}")));
        }
        if dim == 0 {
            has_zero = true;
        }
    }
    if has_zero {
        return Ok(0);
    }
    dims.iter().try_fold(1usize, |count, &dim| {
        let dim = usize::try_from(dim).map_err(|_| Error::new("element count overflow"))?;
        count.checked_mul(dim).ok_or_else(|| Error::new("element count overflow"))
    })
}

/// コンパイル済みの実行可能体。
pub struct Executable {
    client: Arc<ClientInner>,
    raw: *mut sys::PJRT_LoadedExecutable,
    num_outputs: usize,
    portable: bool,
    /// 非ポータブル実行可能体がコンパイル時に割り当てられた固定デバイス。
    fixed_device: Option<*mut sys::PJRT_Device>,
}

// SAFETY: PJRT_LoadedExecutable は、スレッド安全な PJRT プラグインの前提のもとで
// スレッド間移動および任意スレッドでの破棄ができる。
unsafe impl Send for Executable {}
// SAFETY: PJRT_LoadedExecutable_Execute はスレッド安全な PJRT プラグインの前提のもとで
// 複数スレッドから同時に呼び出せる。
unsafe impl Sync for Executable {}

impl Executable {
    /// 1 回の実行で返す出力バッファの数。
    pub fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    /// 実行時にデバイスを指定できるポータブル実行可能体か。
    pub fn is_portable(&self) -> bool {
        self.portable
    }

    /// 引数バッファを渡して実行し、完了を待って出力バッファを返す。
    ///
    /// 引数バッファは donation しない。MLIR が入力と出力の alias を指定していても全引数を donation の対象から外し、
    /// 実行後も引数バッファを読み出しや次の実行に使える。
    /// ポータブル実行可能体の場合は最初のデバイス（0 番）で実行する。
    ///
    /// # Errors
    ///
    /// 引数バッファの所属クライアントまたは配置デバイスが一致しない場合、
    /// または実行の開始・完了待ちが失敗した場合にエラーを返す。
    pub fn execute(&self, arguments: &[&Buffer]) -> Result<Vec<Buffer>> {
        self.execute_on_device(0, arguments)
    }

    /// 指定したデバイスで引数バッファを渡して実行し、完了を待って出力バッファを返す。
    ///
    /// ポータブル実行可能体では任意のアドレス可能デバイスを指定できる。
    /// 非ポータブル実行可能体では `device_index == 0` のみを受け付ける。
    ///
    /// # Errors
    ///
    /// device_index が範囲外の場合、非ポータブル実行可能体に 0 以外を指定した場合、
    /// 引数バッファが異なるクライアントまたは異なるデバイスに属している場合、
    /// または実行の開始・完了待ちが失敗した場合にエラーを返す。
    pub fn execute_on_device(
        &self,
        device_index: usize,
        arguments: &[&Buffer],
    ) -> Result<Vec<Buffer>> {
        let (execute_device, target_device) = if self.portable {
            let device = self.client.device(device_index)?;
            (device, device)
        } else if device_index == 0 {
            let fixed = self.fixed_device.unwrap_or(self.client.devices[0]);
            (ptr::null_mut(), fixed)
        } else {
            return Err(Error::new(format!(
                "non-portable executable cannot run on device {device_index}"
            )));
        };
        for (index, buffer) in arguments.iter().enumerate() {
            if !Arc::ptr_eq(&buffer.client, &self.client) {
                return Err(Error::new(format!(
                    "argument {index} belongs to a different PJRT client"
                )));
            }
            if buffer.device != target_device {
                return Err(Error::new(format!(
                    "argument {index} is placed on a different device than execution target"
                )));
            }
        }
        let plugin = &self.client.plugin;
        let execute_fn = api_fn!(plugin, PJRT_LoadedExecutable_Execute);
        let argument_list = arguments.iter().map(|buffer| buffer.raw).collect::<Vec<_>>();
        // 引数は借用しているため、MLIR が入力と出力の alias を指定していても donation させない。
        let non_donatable = (0..argument_list.len() as i64).collect::<Vec<_>>();
        // SAFETY: PJRT_ExecuteOptions は全ビット 0 を有効な値とする。
        let mut options: sys::PJRT_ExecuteOptions = unsafe { zeroed_args() };
        options.struct_size = sys::PJRT_ExecuteOptions_STRUCT_SIZE as usize;
        options.non_donatable_input_indices = non_donatable.as_ptr();
        options.num_non_donatable_input_indices = non_donatable.len();
        let argument_lists = [argument_list.as_ptr()];
        let mut output_list = vec![ptr::null_mut::<sys::PJRT_Buffer>(); self.num_outputs];
        let output_lists = [output_list.as_mut_ptr()];
        let mut complete_events = [ptr::null_mut::<sys::PJRT_Event>()];
        // SAFETY: PJRT_LoadedExecutable_Execute_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_LoadedExecutable_Execute_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE as usize;
        args.executable = self.raw;
        args.options = &mut options;
        args.argument_lists = argument_lists.as_ptr();
        args.num_devices = 1;
        args.num_args = argument_list.len();
        args.output_lists = output_lists.as_ptr();
        args.device_complete_events = complete_events.as_mut_ptr();
        args.execute_device = execute_device;
        // SAFETY: 引数と出力の配列は [1, num_args] と [1, num_outputs] の形で、
        // donation しない引数の添字の配列と共に呼び出し中に生存する。
        // また全引数が同一クライアントかつ target_device に配置済みであることを直前で検証した。
        plugin.check(unsafe { execute_fn(&mut args) })?;
        let mut outputs = Vec::with_capacity(output_list.len());
        let mut null_output = false;
        for raw in output_list {
            if raw.is_null() {
                null_output = true;
            } else {
                outputs.push(Buffer {
                    client: Arc::clone(&self.client),
                    raw,
                    device: target_device,
                });
            }
        }
        plugin.await_event(complete_events[0])?;
        if null_output {
            return Err(Error::new("PJRT_LoadedExecutable_Execute returned null output buffer"));
        }
        Ok(outputs)
    }

    fn query_fixed_device(&self) -> Result<*mut sys::PJRT_Device> {
        let plugin = &self.client.plugin;
        let Some(devices_fn) = api_entry!(plugin, PJRT_LoadedExecutable_AddressableDevices) else {
            return Ok(self.client.devices[0]);
        };
        // SAFETY: PJRT_LoadedExecutable_AddressableDevices_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_LoadedExecutable_AddressableDevices_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_LoadedExecutable_AddressableDevices_Args_STRUCT_SIZE as usize;
        args.executable = self.raw;
        // SAFETY: raw は生存中の PJRT_LoadedExecutable。
        plugin.check(unsafe { devices_fn(&mut args) })?;
        if args.addressable_devices.is_null() || args.num_addressable_devices == 0 {
            return Err(Error::new("non-portable executable has no addressable devices"));
        }
        // SAFETY: プラグインは executable が所有する num_addressable_devices 個の配列を返す。
        let devices = unsafe {
            std::slice::from_raw_parts(args.addressable_devices, args.num_addressable_devices)
        };
        Ok(devices[0])
    }

    fn query_num_outputs(&self) -> Result<usize> {
        let plugin = &self.client.plugin;
        let get_fn = api_fn!(plugin, PJRT_LoadedExecutable_GetExecutable);
        let num_outputs_fn = api_fn!(plugin, PJRT_Executable_NumOutputs);
        let destroy_fn = api_fn!(plugin, PJRT_Executable_Destroy);
        // SAFETY: PJRT_LoadedExecutable_GetExecutable_Args は全ビット 0 を有効な値とする。
        let mut get_args: sys::PJRT_LoadedExecutable_GetExecutable_Args = unsafe { zeroed_args() };
        get_args.struct_size = sys::PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE as usize;
        get_args.loaded_executable = self.raw;
        // SAFETY: raw は生存中の PJRT_LoadedExecutable。
        plugin.check(unsafe { get_fn(&mut get_args) })?;
        // SAFETY: PJRT_Executable_NumOutputs_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Executable_NumOutputs_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Executable_NumOutputs_Args_STRUCT_SIZE as usize;
        args.executable = get_args.executable;
        // SAFETY: executable は直前に取得した未解放の PJRT_Executable。
        let result = plugin.check(unsafe { num_outputs_fn(&mut args) });
        // SAFETY: PJRT_Executable_Destroy_Args は全ビット 0 を有効な値とする。
        let mut destroy_args: sys::PJRT_Executable_Destroy_Args = unsafe { zeroed_args() };
        destroy_args.struct_size = sys::PJRT_Executable_Destroy_Args_STRUCT_SIZE as usize;
        destroy_args.executable = get_args.executable;
        // SAFETY: GetExecutable が返した PJRT_Executable は呼び出し側が解放する。
        let destroy_result = plugin.check(unsafe { destroy_fn(&mut destroy_args) });
        result?;
        destroy_result?;
        Ok(args.num_outputs)
    }
}

impl Drop for Executable {
    fn drop(&mut self) {
        let plugin = &self.client.plugin;
        let Some(destroy) = api_entry!(plugin, PJRT_LoadedExecutable_Destroy) else {
            return;
        };
        // SAFETY: PJRT_LoadedExecutable_Destroy_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_LoadedExecutable_Destroy_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE as usize;
        args.executable = self.raw;
        // SAFETY: raw は未解放の PJRT_LoadedExecutable で、以後使わない。
        let error = unsafe { destroy(&mut args) };
        plugin.destroy_error(error);
    }
}

/// デバイス上のバッファ。
pub struct Buffer {
    client: Arc<ClientInner>,
    raw: *mut sys::PJRT_Buffer,
    device: *mut sys::PJRT_Device,
}

// SAFETY: PJRT_Buffer は、スレッド安全な PJRT プラグインの前提のもとで
// スレッド間移動および任意スレッドでの破棄ができる。
unsafe impl Send for Buffer {}
// SAFETY: PJRT_Buffer の読み取りと非 donation 引数渡しは、スレッド安全な PJRT プラグインの前提のもとで
// 複数スレッドから同時に行える。
unsafe impl Sync for Buffer {}

impl Buffer {
    /// バッファの次元を返す。
    ///
    /// # Errors
    ///
    /// PJRT_Buffer_Dimensions が失敗した場合にエラーを返す。
    pub fn dims(&self) -> Result<Vec<i64>> {
        let plugin = &self.client.plugin;
        let dims_fn = api_fn!(plugin, PJRT_Buffer_Dimensions);
        // SAFETY: PJRT_Buffer_Dimensions_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Buffer_Dimensions_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Buffer_Dimensions_Args_STRUCT_SIZE as usize;
        args.buffer = self.raw;
        // SAFETY: raw は生存中の PJRT_Buffer。
        plugin.check(unsafe { dims_fn(&mut args) })?;
        if args.num_dims == 0 {
            return Ok(Vec::new());
        }
        // SAFETY: dims は buffer が所有する num_dims 個の配列。
        Ok(unsafe { std::slice::from_raw_parts(args.dims, args.num_dims) }.to_vec())
    }

    fn element_type(&self) -> Result<u32> {
        let plugin = &self.client.plugin;
        let type_fn = api_fn!(plugin, PJRT_Buffer_ElementType);
        // SAFETY: PJRT_Buffer_ElementType_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Buffer_ElementType_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Buffer_ElementType_Args_STRUCT_SIZE as usize;
        args.buffer = self.raw;
        // SAFETY: raw は生存中の PJRT_Buffer。
        plugin.check(unsafe { type_fn(&mut args) })?;
        Ok(args.type_)
    }

    /// バッファを行優先の密な配置でホストへ読み出す。
    ///
    /// # Errors
    ///
    /// 要素型が T と一致しない場合、または転送に失敗した場合にエラーを返す。
    pub fn to_host<T: Element>(&self) -> Result<Vec<T>> {
        let element_type = self.element_type()?;
        if element_type != T::BUFFER_TYPE {
            return Err(Error::new(format!(
                "buffer element type {element_type} does not match requested type {}",
                T::BUFFER_TYPE
            )));
        }
        let dims = self.dims()?;
        let element_count = element_count(&dims)?;
        let byte_len = element_count
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::new("host buffer byte size overflow"))?;
        let plugin = &self.client.plugin;
        let to_host_fn = api_fn!(plugin, PJRT_Buffer_ToHostBuffer);
        // デバイス固有のタイル配置を避けるため、ホスト側は行優先の配置を明示する。
        let mut stack_minor_to_major = [0i64; 8];
        let heap_minor_to_major: Vec<i64>;
        let minor_to_major: &[i64] = if dims.len() <= stack_minor_to_major.len() {
            for (slot, dim) in stack_minor_to_major.iter_mut().zip((0..dims.len() as i64).rev()) {
                *slot = dim;
            }
            &stack_minor_to_major[..dims.len()]
        } else {
            heap_minor_to_major = (0..dims.len() as i64).rev().collect();
            &heap_minor_to_major
        };
        // SAFETY: PJRT_Buffer_MemoryLayout は全ビット 0 を有効な値とする。
        let mut layout: sys::PJRT_Buffer_MemoryLayout = unsafe { zeroed_args() };
        layout.struct_size = sys::PJRT_Buffer_MemoryLayout_STRUCT_SIZE as usize;
        layout.type_ = sys::PJRT_Buffer_MemoryLayout_Type_PJRT_Buffer_MemoryLayout_Type_Tiled;
        // SAFETY: tiled はゼロ初期化済みの union フィールドで、Tiled 型を指定して使う。
        let tiled = unsafe { &mut layout.__bindgen_anon_1.tiled };
        tiled.struct_size = sys::PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE as usize;
        tiled.minor_to_major = minor_to_major.as_ptr();
        tiled.minor_to_major_size = minor_to_major.len();

        // SAFETY: PJRT_Buffer_ToHostBuffer_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Buffer_ToHostBuffer_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE as usize;
        args.src = self.raw;
        args.host_layout = &mut layout;
        // SAFETY: dst が null の呼び出しはサイズ照会であり、ホスト領域に書き込まない。
        plugin.check(unsafe { to_host_fn(&mut args) })?;
        plugin.await_event(args.event)?;
        if args.dst_size != byte_len {
            return Err(Error::new(format!(
                "host transfer size {} does not match static shape size {byte_len}",
                args.dst_size
            )));
        }
        if byte_len == 0 {
            return Ok(Vec::new());
        }

        let mut out = Vec::<T>::new();
        let mut bytes = Vec::<u8>::new();
        args.dst = if T::DIRECT_TO_HOST {
            out = Vec::with_capacity(element_count);
            out.spare_capacity_mut().as_mut_ptr().cast::<c_void>()
        } else {
            bytes = vec![0; byte_len];
            bytes.as_mut_ptr().cast::<c_void>()
        };
        args.event = ptr::null_mut();
        // SAFETY: dst は照会済みのサイズを確保してあり、完了イベントまで生存する。
        plugin.check(unsafe { to_host_fn(&mut args) })?;
        if args.event.is_null() {
            // プラグインが契約に反して完了イベントを返さなかった場合、転送先を解放できない。
            std::mem::forget(out);
            std::mem::forget(bytes);
            return Err(Error::new("host transfer did not return a completion event"));
        }
        plugin.await_event(args.event)?;
        if T::DIRECT_TO_HOST {
            // SAFETY: PJRT が照会済みのサイズを転送し、T は任意のビット列を受け取れる。
            unsafe { out.set_len(element_count) };
            return Ok(out);
        }
        Ok(bytes.chunks_exact(size_of::<T>()).map(T::from_ne_bytes).collect())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let plugin = &self.client.plugin;
        let Some(destroy) = api_entry!(plugin, PJRT_Buffer_Destroy) else {
            return;
        };
        // SAFETY: PJRT_Buffer_Destroy_Args は全ビット 0 を有効な値とする。
        let mut args: sys::PJRT_Buffer_Destroy_Args = unsafe { zeroed_args() };
        args.struct_size = sys::PJRT_Buffer_Destroy_Args_STRUCT_SIZE as usize;
        args.buffer = self.raw;
        // SAFETY: raw は未解放の PJRT_Buffer で、以後使わない。
        let error = unsafe { destroy(&mut args) };
        plugin.destroy_error(error);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_options_encode_single_device_build() {
        // executable_build_options のメッセージ長が後続のバイト数と一致する。
        assert_eq!(COMPILE_OPTIONS[0], 0x1a);
        assert_eq!(COMPILE_OPTIONS[1] as usize, COMPILE_OPTIONS.len() - 2);
        // PORTABLE_COMPILE_OPTIONS は先頭に COMPILE_OPTIONS を持ち、
        // 末尾に compile_portable_executable（フィールド 4, varint 1）が続く。
        assert!(PORTABLE_COMPILE_OPTIONS.starts_with(COMPILE_OPTIONS));
        assert_eq!(&PORTABLE_COMPILE_OPTIONS[COMPILE_OPTIONS.len()..], &[0x20, 0x01]);
    }

    #[test]
    fn element_count_rejects_negative_dims() {
        assert_eq!(element_count(&[2, 3]).unwrap(), 6);
        assert_eq!(element_count(&[]).unwrap(), 1);
        assert_eq!(element_count(&[i64::MAX, i64::MAX, 0]).unwrap(), 0);
        assert!(element_count(&[i64::MAX, 0, -1]).is_err());
        assert!(element_count(&[2, -1]).is_err());
    }
}
