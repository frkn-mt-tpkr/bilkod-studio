declare module 'heic2any' {
  export interface Heic2AnyOptions {
    blob: Blob;
    toType?: 'image/png' | 'image/jpeg' | 'image/gif';
    quality?: number;
    multiple?: boolean;
  }

  export default function heic2any(options: Heic2AnyOptions): Promise<Blob | Blob[]>;
}
