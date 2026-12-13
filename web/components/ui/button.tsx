import { cva, type VariantProps } from "class-variance-authority";
import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

const variants = cva("ui-button inline-flex items-center justify-center gap-2", {
  variants: { variant: { primary: "ui-primary", outline: "ui-outline", ghost: "ui-ghost" } },
  defaultVariants: { variant: "primary" },
});

export function Button({ className, variant, type = "button", ...props }:
  ComponentProps<"button"> & VariantProps<typeof variants>) {
  return <button type={type} className={cn(variants({ variant }), className)} {...props} />;
}
