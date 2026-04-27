import { forwardRef, type InputHTMLAttributes } from "react";
import { cn } from "@/lib/utils";

interface SliderProps extends Omit<InputHTMLAttributes<HTMLInputElement>, "type"> {
  showValue?: boolean;
  valueLabel?: string;
}

export const Slider = forwardRef<HTMLInputElement, SliderProps>(
  ({ className, showValue = true, valueLabel, ...props }, ref) => {
    const v = (props.value ?? props.defaultValue ?? 0) as number | string;
    return (
      <div className="space-y-2">
        <input
          ref={ref}
          type="range"
          className={cn(
            "h-2 w-full cursor-pointer appearance-none rounded-full bg-[var(--color-muted)]",
            "[&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:h-4 [&::-webkit-slider-thumb]:w-4",
            "[&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-[var(--color-primary)]",
            "[&::-webkit-slider-thumb]:transition-transform hover:[&::-webkit-slider-thumb]:scale-110",
            "[&::-moz-range-thumb]:h-4 [&::-moz-range-thumb]:w-4 [&::-moz-range-thumb]:rounded-full",
            "[&::-moz-range-thumb]:bg-[var(--color-primary)] [&::-moz-range-thumb]:border-0",
            "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-ring)]",
            className,
          )}
          {...props}
        />
        {showValue && (
          <div className="flex items-center justify-between text-xs text-[var(--color-muted-foreground)] tabular-nums">
            <span>{props.min}</span>
            <span className="font-medium text-[var(--color-foreground)]">
              {valueLabel ?? String(v)}
            </span>
            <span>{props.max}</span>
          </div>
        )}
      </div>
    );
  },
);
Slider.displayName = "Slider";
