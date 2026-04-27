import { cn } from "@/lib/utils";

interface Props {
  soft?: boolean;
  className?: string;
}

export function Aurora({ soft, className }: Props) {
  return <div aria-hidden className={cn("aurora", soft && "aurora--soft", className)} />;
}
