import DashboardShell from "@/app/components/dashboard/DashboardShell";
import { WorkspaceProvider } from "@/app/components/dashboard/WorkspaceProvider";

export default function DashboardLayout({ children }: { children: React.ReactNode }) {
  return <WorkspaceProvider><DashboardShell>{children}</DashboardShell></WorkspaceProvider>;
}
