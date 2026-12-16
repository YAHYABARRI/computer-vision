import type { ComponentProps } from 'react'
import * as SwitchPrimitive from '@radix-ui/react-switch'
import { cn } from '@/lib/utils'

export function Switch({ className, ...props }: ComponentProps<typeof SwitchPrimitive.Root>) {
  return <SwitchPrimitive.Root data-slot="switch" className={cn('switch', className)} {...props}>
    <SwitchPrimitive.Thumb data-slot="switch-thumb" className="switch-thumb" />
  </SwitchPrimitive.Root>
}
