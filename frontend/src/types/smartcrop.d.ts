declare module 'smartcrop' {
  export interface CropRect {
    x: number;
    y: number;
    width: number;
    height: number;
  }

  export interface CropBoostRegion {
    x: number;
    y: number;
    width: number;
    height: number;
    weight: number;
  }

  export interface CropOptions {
    width: number;
    height: number;
    minScale?: number;
    ruleOfThirds?: boolean;
    boost?: CropBoostRegion[];
  }

  export interface CropResult {
    topCrop: CropRect;
  }

  export function crop(
    image: HTMLImageElement | HTMLCanvasElement | ImageBitmap,
    options: CropOptions
  ): Promise<CropResult>;

  const smartcrop: {
    crop: typeof crop;
  };

  export default smartcrop;
}
