-- Private bucket for direct browser uploads. Run once in Supabase Dashboard -> SQL Editor.
-- No storage policies are needed: the app issues signed URLs with the service role key.
insert into storage.buckets (id, name, public, file_size_limit)
values ('audit-uploads', 'audit-uploads', false, 52428800)
on conflict (id) do update set public = false, file_size_limit = 52428800;
