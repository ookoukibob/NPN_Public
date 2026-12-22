import { PageHeader } from '@/app/layout/PageHeader'
import { CalculatorView } from '@/features/calculator'

export function CalculatorPage() {
  return (
    <PageHeader
      title="Calculator"
      description="Select a mathematical model, enter explicit inputs and inspect the full calculation trace."
    >
      <CalculatorView />
    </PageHeader>
  )
}