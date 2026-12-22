import { Navigate, type RouteObject } from 'react-router-dom'
import { AppLayout } from './layout/AppLayout'
import { CalculatorPage } from './pages/CalculatorPage'
import { DataSourcesPage } from './pages/DataSourcesPage'
import { DrugDetailPage } from './pages/DrugDetailPage'
import { DrugLibraryPage } from './pages/DrugLibraryPage'
import { DrugNewPage } from './pages/DrugNewPage'
import { ExperimentalDatasetsPage } from './pages/ExperimentalDatasetsPage'
import { ImportExportPage } from './pages/ImportExportPage'
import { NotFoundPage } from './pages/NotFoundPage'
import { SettingsPage } from './pages/SettingsPage'
import { SimulationPage } from './pages/SimulationPage'

/**
 * Central route table. Views live under src/app/pages; feature-specific UI
 * components are added under src/features/<feature>/ and mounted here.
 */
export const routes: RouteObject[] = [
  {
    path: '/',
    element: <AppLayout />,
    children: [
      { index: true, element: <Navigate to="/library" replace /> },
      { path: 'library', element: <DrugLibraryPage /> },
      // Static segment outranks :drugId; listed first for readability.
      { path: 'library/new', element: <DrugNewPage /> },
      { path: 'library/:drugId', element: <DrugDetailPage /> },
      { path: 'calculator', element: <CalculatorPage /> },
      { path: 'simulation', element: <SimulationPage /> },
      { path: 'experiments', element: <ExperimentalDatasetsPage /> },
      { path: 'data-sources', element: <DataSourcesPage /> },
      { path: 'import-export', element: <ImportExportPage /> },
      { path: 'settings', element: <SettingsPage /> },
      { path: '*', element: <NotFoundPage /> },
    ],
  },
]
